#!/usr/bin/env bash
# Capture an Nsight Systems trace of the pi0.5 DROID benchmark.
#
#   ./nsys_profile_pi05.sh [outdir]
#
# Notes that matter for this workload:
#  * --cuda-graph-trace=node is REQUIRED. pi0.5 replays captured CUDA graphs;
#    without node-level tracing each replay shows up as one opaque blob and you
#    cannot see the per-kernel time inside the 10 action_gen steps.
#  * Server startup takes ~100 s (weight load + 13 graph captures). We delay the
#    capture window past it so the report is only the benchmark.
#  * `mstar serve` does NOT forward --enable-nvtx, so we invoke
#    mstar.api_server.entrypoint directly with the same argv that cli/main.py
#    _serve() builds, plus --enable-nvtx, to get mstar's own NVTX ranges.
#  * Workers are separate processes (mp.get_context("spawn")); nsys follows the
#    process tree, and --trace-fork-before-exec=true makes that reliable.
#  * Tracing perturbs timing. Use this report for ATTRIBUTION (where the time
#    goes), not for headline latency numbers.
set -uo pipefail

REPO=/home/cong/repo/mstar
ENVBIN=/home/cong/miniforge3/envs/mstar/bin
OUT=${1:-/home/cong/mstar_runs/nsys_$(date +%Y%m%d_%H%M%S)}
PORT=8000
DELAY=140        # seconds before the capture window opens
DURATION=70      # seconds of capture

mkdir -p "$OUT"
echo "output: $OUT"

nsys profile \
  --output "$OUT/pi05" \
  --force-overwrite true \
  --trace=cuda,nvtx,osrt \
  --cuda-graph-trace=node \
  --trace-fork-before-exec=true \
  --sample=none \
  --delay "$DELAY" \
  --duration "$DURATION" \
  env PATH="$ENVBIN:$PATH" \
      CUDA_VISIBLE_DEVICES=0 \
      CPATH=/home/cong/miniforge3/envs/mstar/lib/python3.12/site-packages/nvidia/cu13/include \
      LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/cuda-13.3/targets/x86_64-linux/lib/stubs \
      "$ENVBIN/python" -m mstar.api_server.entrypoint \
        --config "$REPO/configs/pi05_droid.yaml" \
        --host 0.0.0.0 --port "$PORT" \
        --socket-path-prefix "/tmp/mstar_$(whoami)/" \
        --upload-dir "/tmp/mstar_uploads_$(whoami)/" \
        --tensor-comm-protocol SHM \
        --cache-dir /home/cong/pi05 \
        --log-level INFO \
        --log-stats-file "$OUT/prof.txt" \
        --enable-nvtx \
        > "$OUT/server.log" 2>&1 &
NSYS_PID=$!
echo "nsys pid $NSYS_PID; waiting for server..."

for _ in $(seq 1 40); do
  ss -ltn 2>/dev/null | grep -q ":$PORT" && break
  sleep 5
done
ss -ltn 2>/dev/null | grep -q ":$PORT" || { echo "server never came up; see $OUT/server.log"; exit 1; }
echo "server ready at $(date +%T)"

# Warm the server OUTSIDE the capture window so the trace shows steady state.
cd "$REPO"
PATH="$ENVBIN:$PATH" PYTHONPATH="$REPO" python benchmark/runner.py \
  --url "http://localhost:$PORT" --model pi05 --dataset droid \
  --request-type vision_language_action --num-requests 30 --num-warmup 10 \
  --max-concurrency 1 --profiling-type closed_loop \
  --droid-hf-cache /home/cong/.cache/huggingface \
  --local-cache "$REPO/mstar-benchmark-cache/" \
  --output-dir "$OUT/bench_warm" > "$OUT/bench_warm.log" 2>&1
echo "warm run done at $(date +%T)"

# Sleep until the capture window is open, then run the traced benchmark.
while [ ! -f "$OUT/pi05.nsys-rep" ] && ! pgrep -f "nsys.*capture" >/dev/null 2>&1; do
  break
done
echo "waiting for capture window (opens ~${DELAY}s after launch)..."
sleep 25

PATH="$ENVBIN:$PATH" PYTHONPATH="$REPO" python benchmark/runner.py \
  --url "http://localhost:$PORT" --model pi05 --dataset droid \
  --request-type vision_language_action --num-requests 30 --num-warmup 10 \
  --max-concurrency 1 --profiling-type closed_loop \
  --droid-hf-cache /home/cong/.cache/huggingface \
  --local-cache "$REPO/mstar-benchmark-cache/" \
  --output-dir "$OUT/bench_traced" > "$OUT/bench_traced.log" 2>&1
echo "traced run done at $(date +%T)"

echo "waiting for nsys to finalize the report..."
wait $NSYS_PID 2>/dev/null
ls -lh "$OUT"/*.nsys-rep 2>/dev/null || echo "no report produced"
echo
echo "Analyze with:"
echo "  nsys stats --report cuda_gpu_kern_sum $OUT/pi05.nsys-rep | head -30"
echo "  nsys stats --report nvtx_sum         $OUT/pi05.nsys-rep | head -30"
echo "  nsys stats --report cuda_gpu_trace   $OUT/pi05.nsys-rep | head"
