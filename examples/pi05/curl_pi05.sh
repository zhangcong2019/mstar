#!/bin/bash
# Pi0.5 (vision-language-action) curl example against a running mstar server.
#
#   mstar serve pi05                             # or: mstar-serve --config configs/pi05.yaml
#   ./examples/pi05/curl_pi05.sh                 # bundled block-stacking scene
#   ./examples/pi05/curl_pi05.sh base.png left.png right.png
#   HOST=10.0.0.5 PORT=8001 TEXT="stack the green block" ./examples/pi05/curl_pi05.sh
#
# Pi0.5 has no OpenAI-compatible route — actions aren't an OpenAI modality — so
# it is served over the native /generate endpoint with output_modalities=action.
set -euo pipefail
HOST=${HOST:-localhost}
PORT=${PORT:-8000}
BASE="http://${HOST}:${PORT}"
TEXT=${TEXT:-"pick up the red block"}
ACTION_DIM=${ACTION_DIM:-32}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# ---- three camera images: base, left wrist, right wrist (order matters) ------
# num_cameras=3 in mstar/model/pi05/config.py. The server infers each file's
# modality from its filename extension, so keep the .png/.jpg suffix — a file it
# can't classify comes back as a 400.
#
# The bundled scene is a pile of coloured foam blocks: base_cam.png is the full
# 224x224 scene, and the two wrist views are oblique close-ups on a red cube
# (derived from red_block.png — regenerate with make_pi05_cameras.py).
if [[ $# -ge 3 ]]; then
  IMAGES=("$1" "$2" "$3")
else
  IMAGES=(
    "${HERE}/base_cam.png"
    "${HERE}/left_wrist_cam.png"
    "${HERE}/right_wrist_cam.png"
  )
  for img in "${IMAGES[@]}"; do
    if [[ ! -f "${img}" ]]; then
      echo "missing ${img} — regenerate with: python3 ${HERE}/make_pi05_cameras.py" >&2
      exit 1
    fi
  done
fi

# ---- robot state -------------------------------------------------------------
# Proprioceptive state rides in model_kwargs, not as a file: values normalized
# to [-1, 1], zero-padded to state_dim=32. The server digitizes them into 256
# bins and splices them into the prompt as
#   "Task: <text>, State: <bin0> ... <bin31>;\nAction: "
# Padding is the client's job — Pi05Model.process_prompt does not pad.
STATE=$(python3 -c "
import json
s = [0.0] * ${ACTION_DIM}
s[:6] = [0.1, -0.2, 0.35, 0.0, 0.5, -0.1]
print(json.dumps({'robot_state': s}))
")

echo "text:   ${TEXT}"
echo "images: ${IMAGES[*]}"
echo "POST    ${BASE}/generate"
echo

if ! curl -s -m 5 --noproxy "${HOST}" -o /dev/null "${BASE}/health"; then
  echo "no mstar server at ${BASE} — start one with:  mstar serve pi05" >&2
  exit 1
fi

# ---- blocking request --------------------------------------------------------
# --max-time is generous: the first request after a server start pays the full
# torch.compile cost on both the SigLIP vit_encoder and the Gemma LLM, which is
# often 1-3 minutes.
echo "== /generate -> robot actions (blocking) =="
# --fail-with-body: on a 4xx/5xx, still write the body — FastAPI puts the
# server-side exception message in its "detail" field, which beats grepping logs.
if ! curl -sS --fail-with-body --noproxy "${HOST}" --max-time 600 "${BASE}/generate" \
  -F "files=@${IMAGES[0]};type=image/png" \
  -F "files=@${IMAGES[1]};type=image/png" \
  -F "files=@${IMAGES[2]};type=image/png" \
  -F "text=${TEXT}" \
  -F 'input_modalities=image,text' \
  -F 'output_modalities=action' \
  -F 'streaming=false' \
  -F "model_kwargs=${STATE}" \
  -o actions.json
then
  echo "request failed; server said:" >&2
  cat actions.json >&2 2>/dev/null || true
  echo >&2
  exit 1
fi
echo "wrote actions.json"

# The action trajectory is base64-encoded float32 bytes of an
# [action_horizon, action_dim] tensor — [50, 32] by default, or [15, 32] under
# configs/pi05_droid.yaml. action_horizon is baked into the CUDA-graph captures,
# so it is a server-init setting (yaml model_kwargs), never per-request.
python3 - "${ACTION_DIM}" <<'PY'
import base64, json, sys
import numpy as np
action_dim = int(sys.argv[1])
payload = json.load(open("actions.json"))
chunks = payload.get("outputs", {}).get("action", [])
if not chunks:
    print("no action chunk in response:", json.dumps(payload)[:400])
    raise SystemExit(1)
a = np.frombuffer(base64.b64decode(chunks[0]["data"]), dtype=np.float32)
a = a.reshape(-1, action_dim)
print(f"action trajectory shape: {a.shape}")
print(f"  abs max:  {float(np.abs(a).max()):.4f}")
print(f"  mean abs: {float(np.abs(a).mean()):.4f}")
print(f"  first step (8 dims): {a[0, :8].tolist()}")
print(f"  last step  (8 dims): {a[-1, :8].tolist()}")
PY
echo

# ---- streaming request -------------------------------------------------------
# Same call with streaming=true returns NDJSON: one JSON object per line, each
# with {request_id, modality, data (base64), metadata}.
echo "== /generate -> robot actions (streaming NDJSON) =="
curl -sSN --fail-with-body --noproxy "${HOST}" --max-time 600 "${BASE}/generate" \
  -F "files=@${IMAGES[0]};type=image/png" \
  -F "files=@${IMAGES[1]};type=image/png" \
  -F "files=@${IMAGES[2]};type=image/png" \
  -F "text=${TEXT}" \
  -F 'input_modalities=image,text' \
  -F 'output_modalities=action' \
  -F 'streaming=true' \
  -F "model_kwargs=${STATE}" \
| while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
  python3 -c '
import base64, json, sys
import numpy as np

msg = json.loads(sys.argv[1])
data = base64.b64decode(msg.get("data") or "")
modality = msg.get("modality")
print(f"chunk: modality={modality} metadata={msg.get('"'"'metadata'"'"')}")
if modality == "action":
  action_dim = int(sys.argv[2])
  actions = np.frombuffer(data, dtype=np.float32).reshape(-1, action_dim)
  np.set_printoptions(threshold=np.inf, linewidth=200)
  print(f"decoded action shape: {actions.shape}")
  print(actions)
else:
  print(data.decode("utf-8", errors="replace"))
' "${line}" "${ACTION_DIM}"
  done
echo
