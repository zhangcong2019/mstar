#!/usr/bin/env bash
# Run the pi0.5 DROID latency benchmark against mstar.
#
#   ./run_mstar_bench.sh              # 3 runs against a server already on :8000
#   ./run_mstar_bench.sh -n 5         # 5 runs
#   ./run_mstar_bench.sh --launch     # launch a fresh server first, then run
#
# The first run after a server launch is ~19 ms optimistic and is reported
# separately rather than folded into the aggregate. See perf_pi05_droid.md,
# "MStar Run 3 Series -- Cold-Start Artifact Identified".
set -uo pipefail

REPO=/home/cong/repo/mstar
ENVBIN=/home/cong/miniforge3/envs/mstar/bin
PORT=8000
RUNS=3
LAUNCH=0
PROF=""

while [ $# -gt 0 ]; do
  case "$1" in
    -n) RUNS="$2"; shift 2 ;;
    --launch) LAUNCH=1; shift ;;
    --port) PORT="$2"; shift 2 ;;
    --prof-file) PROF="$2"; shift 2 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done

RUN=/home/cong/mstar_runs/$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN"
echo "run dir: $RUN"

if [ "$LAUNCH" = 1 ]; then
  echo "launching server on :$PORT ..."
  # --log-stats-file is REQUIRED: the server hangs on the first request without it.
  ( cd "$RUN" && nohup env \
      PATH="$ENVBIN:$PATH" \
      CPATH=/home/cong/miniforge3/envs/mstar/lib/python3.12/site-packages/nvidia/cu13/include \
      LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/cuda-13.3/targets/x86_64-linux/lib/stubs \
      "$ENVBIN/mstar" serve pi05 --gpus 0 --port "$PORT" \
      --cache-dir /home/cong/pi05 \
      --config "$REPO/configs/pi05_droid.yaml" \
      --log-stats-file "$RUN/prof.txt" --log-level INFO > "$RUN/server.log" 2>&1 & )
  for _ in $(seq 1 60); do
    ss -ltn 2>/dev/null | grep -q ":$PORT" && break
    sleep 5
  done
  ss -ltn 2>/dev/null | grep -q ":$PORT" || { echo "server failed to start; see $RUN/server.log"; exit 1; }
  echo "server ready"
  PROF="$RUN/prof.txt"
else
  ss -ltn 2>/dev/null | grep -q ":$PORT" || {
    echo "nothing listening on :$PORT -- pass --launch to start one"; exit 1; }
  echo "using existing server on :$PORT"
fi

nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader | sed 's/^/gpu before: /'

for i in $(seq 1 "$RUNS"); do
  PATH="$ENVBIN:$PATH" PYTHONPATH="$REPO" \
  python "$REPO/benchmark/runner.py" \
    --url "http://localhost:$PORT" --model pi05 --dataset droid \
    --request-type vision_language_action \
    --num-requests 30 --num-warmup 10 --max-concurrency 1 \
    --profiling-type closed_loop \
    --droid-hf-cache /home/cong/.cache/huggingface \
    --local-cache "$REPO/mstar-benchmark-cache/" \
    --output-dir "$RUN/bench_$i" > "$RUN/bench_$i.log" 2>&1 \
    || { echo "run $i FAILED, see $RUN/bench_$i.log"; continue; }
  "$ENVBIN/python" - "$RUN/bench_$i/results.json" "$i" <<'PY'
import json, statistics as s, sys
j = json.load(open(sys.argv[1]))
v = sorted(r["jct_ms"] for r in j["per_request"])
print(f"  run {sys.argv[2]}: mean={j['jct_mean_ms']:6.2f} med={j['jct_median_ms']:6.2f} "
      f"p95={j['jct_p95_ms']:6.2f} std={s.pstdev(v):4.2f} "
      f"min={v[0]:6.2f} max={v[-1]:6.2f} thr={j['request_throughput']:5.2f} req/s")
PY
done

nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader | sed 's/^/gpu after:  /'

echo
"$ENVBIN/python" - "$RUN" "$RUNS" "$LAUNCH" <<'PY'
import json, os, statistics as s, sys
R, n, launched = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
means = []
for i in range(1, n + 1):
    p = os.path.join(R, f"bench_{i}", "results.json")
    if os.path.exists(p):
        means.append(json.load(open(p))["jct_mean_ms"])
if launched and len(means) > 1:
    print(f"run 1 ({means[0]:.2f} ms) discarded: first run after launch is not representative")
    means = means[1:]
if means:
    print(f"steady-state JCT: mean of means = {s.mean(means):.2f} ms over {len(means)} run(s)"
          + (f", spread = {max(means)-min(means):.2f} ms" if len(means) > 1 else ""))
    print(f"vs openpi non-compiled 48.37 ms -> {s.mean(means)/48.37:.2f}x")
PY

echo
echo "breakdown of the last run:"
"$ENVBIN/python" "$REPO/test/pi05/perf_artifacts/scripts/parse_prof.py" "$PROF" 30 2>/dev/null \
  || echo "  (no stats file: pass --prof-file <path> for an already-running server,\n   i.e. the --log-stats-file path it was launched with)"
echo
echo "artifacts in $RUN"
