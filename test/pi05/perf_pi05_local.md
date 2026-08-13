# Pi0.5 Local Performance Notes

Date: 2026-08-04

## Environment

- Repo: `/home/cong/repo/mstar`
- Conda env: `mstar`
- Server: `mstar serve pi05 --gpus 0 --port 8000 --cache-dir ~/pi05`
- Endpoint: `http://localhost:8000/generate`
- Cache dir: `~/pi05`
- Model checkpoint: `lerobot/pi05_base`
- Output action shape: `(50, 32)`

CUDA path fixes used for this machine:

```bash
export CPATH=/home/cong/miniforge3/envs/mstar/lib/python3.12/site-packages/nvidia/cu13/include:${CPATH:-}
export LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/cuda-13.3/targets/x86_64-linux/lib/stubs:${LIBRARY_PATH:-}
```

## Smoke Validation

Command:

```bash
cd /home/cong/repo/mstar
conda activate mstar
HOST=localhost PORT=8000 python test/pi05/action_request.py
```

Observed output:

```text
action trajectory shape: (50, 32)
  abs max:  0.8805
  mean abs: 0.1518
```

## Batch Benchmark

Command:

```bash
cd /home/cong/repo/mstar
conda activate mstar
HOST=localhost PORT=8000 python test/pi05/batch_test.py --pool 3 --batch-sizes 1 --timeout 180
```

Result:

```text
Pi0.5 Batch Benchmark
  Server  : http://localhost:8000/generate
  Pool    : 3 requests per batch size
  Batches : [1]
  Prompt  : 'pick up the block'
  Images  : 224x224 random RGB PNGs (3 per request)

Batch size = 1  (3 requests, <=1 concurrent)
  Requests : 3 total, 3 ok, 0 failed
  Wall time: 0.279s  |  Throughput: 10.75 req/s
  Latency  : min=0.080s  p50=0.091s  p95=0.105s  p99=0.106s  max=0.106s
  Mean+/-std : 0.092s +/- 0.013s
  Action   : shape=(50, 32)

BENCHMARK SUMMARY
 Batch    OK  Fail      min      p50      p95      p99      max    req/s
     1     3     0    0.080    0.091    0.105    0.106    0.106    10.82
```

Notes:

- This was measured after the server had already started and warmed enough to serve a prior smoke request.
- These numbers are for a small local smoke benchmark with random 224x224 RGB PNG inputs, not a full robotics workload benchmark.
- Startup logs also included Torch/Triton autotune timings and CUDA graph capture details, but those are compile/capture diagnostics rather than end-to-end request latency.