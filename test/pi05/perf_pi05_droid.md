# Pi0.5 DROID-Parity Performance Notes

mstar vs openpi on pi0.5 / DROID, under a matched configuration.

- First measured: 2026-08-06
- Last updated: 2026-08-10
- Superseded measurements are collected in the appendix, not inline.

## Headline

Matched config, exclusive H200, same 30 DROID episodes, `action_horizon=15`,
`num_flow_steps=10`, 3 real camera images per request.

| Metric | mstar | openpi (non-compiled) | Ratio |
|---|---:|---:|---:|
| JCT mean | `74.67 ms` (range `68-90`) | `48.37 ms` (std `0.48`) | `1.54x` slower |
| Throughput | `~13.4 req/s` | `18.33 req/s` | `0.73x` |
| GPU kernel busy | `34.5 ms/req` | `30.86 ms` internal | `1.12x` |

**The gap is not GPU compute.** mstar's kernels are graph-captured, compiled,
and within `~12 %` of openpi's total compute time. Nearly the entire
`26 ms` end-to-end gap is host-side serialization — see
[Root Cause](#root-cause-where-the-gap-is).

Quote the mstar number as a **range**, not a mean. Run-to-run spread is
`20 ms`; see [Measurement Hazards](#measurement-hazards) before citing any
single figure.

## Environment

- Repo: `/home/cong/repo/mstar`, conda env `mstar` (torch 2.13.0+cu130, py3.12)
- Config: `configs/pi05_droid.yaml`, cache `~/pi05`, checkpoint `lerobot/pi05_base`
- Dataset: `lerobot/droid_100` (real DROID episodes, 3 cameras + instruction + state)
- GPU: NVIDIA H200 NVL, 143771 MiB, SM `1785 MHz`, mem `3201 MHz`, 600 W limit
- openpi: `/home/cong/repo/openpi`, checkpoint `gs://openpi-assets/checkpoints/pi05_droid`

The GPU must be **exclusive and cool** (`~44-58 C`, no throttle flags). Both
shared-tenant and thermally-throttled sessions produced numbers off by up to
`2x`; see the appendix.

### Launch

Profiling **off** — use this for published numbers:

```bash
mstar serve pi05 --gpus 0 --port 8000 --cache-dir /home/cong/pi05 \
  --config /home/cong/repo/mstar/configs/pi05_droid.yaml \
  --log-level ERROR
```

Profiling **on** — adds the per-request breakdown, inflates JCT:

```bash
mstar serve pi05 --gpus 0 --port 8000 --cache-dir /home/cong/pi05 \
  --config /home/cong/repo/mstar/configs/pi05_droid.yaml \
  --log-stats-file /tmp/pi05_prof.txt --log-level INFO
```

`--log-stats-file` is the **only** switch that sets `enable_prof`. Full env
prefix (`PATH`, `CPATH`, `LIBRARY_PATH`) is in
`perf_artifacts/scripts/`; `test/pi05/launch_pi05_local.sh` is the maintained
launcher. Use `CONDA_ENV_NAME=mstar` — the openpi env is reserved for
`/home/cong/repo/openpi`.

### Benchmark

```bash
cd /home/cong/repo/mstar && PYTHONPATH=/home/cong/repo/mstar \
  python benchmark/runner.py --url http://localhost:8000 --model pi05 --dataset droid \
    --request-type vision_language_action --num-requests 30 --num-warmup 10 \
    --max-concurrency 1 --profiling-type closed_loop \
    --droid-hf-cache /home/cong/.cache/huggingface \
    --local-cache ./mstar-benchmark-cache/ --output-dir <dir>
```

JCT = Job Completion Time: wall clock for one full request, submit → complete
action chunk, measured client-side with `time.perf_counter()` around the HTTP
POST.

## Configuration Alignment with openpi

`configs/pi05_droid.yaml` overrides exactly one field, `action_horizon: 50 ->
15`. Confirmed in the server log at every launch:

```text
Pi05Model._load_config: applied yaml model_kwargs overrides.
Before={'action_horizon': 50, 'num_flow_steps': 10, 'action_dim': 32}
 -> After={'action_horizon': 15, ...}
```

| Field | Value | Note |
|---|---|---|
| Model | `pi05` / `pi05_droid` | SigLIP So400m/14 + gemma_2b prefix + gemma_300m action expert |
| `action_horizon` | `15` | the sole yaml override |
| `action_dim` | `32` internal | weights bake it in (`action_in_proj [1024,32]`) |
| compared dims | first `8` | openpi also computes 32 then slices in `DroidOutputs` |
| `num_flow_steps` | `10` | Euler flow matching |
| images | `3 x 224x224`, `256` tokens each | all three are **real** DROID cameras |
| prefill | `910` tokens | 768 image + 142 language (instruction + 32 state values) |
| output | `(15, 32)` float32 = 1920 B | `(15, 8)` after the robotics slice |

Image slot mapping, identical on both sides:

```text
observation.images.exterior_image_1_left  -> image 0
observation.images.wrist_image_left       -> image 1
observation.images.exterior_image_2_left  -> image 2
observation.joint_position                -> state[0:7]
observation.gripper_position              -> state[7]
state[8:32]                               -> zeros
```

openpi's DROID input adapter was extended to accept the optional third real
image so that both systems run three real cameras. Before that change openpi
synthesized a dummy third image and masked its tokens out of the LLM prefix,
which mstar has no request-level mechanism to replicate.

**Remaining non-parity:** mstar has no request-level `camera_mask`. This does
not matter for the current comparison (both feed 3 real images, both run the
ViT on all 3, both prefill all 3 token blocks). It would only matter if you
wanted to reproduce openpi's *original* 2-real-image DROID contract. Adding
`camera_mask=[1,1,0]` to the mstar pi05 request path is the open work item.

Fixed rules for any rerun: same episode subset, same prompt string, same state
source and zero-padding, same `action_horizon`/`action_dim`/`num_flow_steps`,
`>=10` warmup requests, compute-only compared against compute-only and JCT
against JCT.

## Results

### mstar, profiling off (current headline)

Two server launches, `10` warmup + `30` timed requests, concurrency 1 per run.
The two series differ only in `--log-level`.

| Series | Run | JCT mean | median | p95 | min | max | std | Throughput |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `INFO` | 1 | `74.37 ms` | `74.10` | `80.54` | `66.09` | `82.05` | `3.85` | `13.38 req/s` |
| `INFO` | 2 | `67.84 ms` | `66.64` | `77.35` | `60.25` | `80.01` | `5.55` | `14.67 req/s` |
| `INFO` | 3 | `69.33 ms` | `69.14` | `76.03` | `62.42` | `77.56` | `3.56` | `14.36 req/s` |
| `ERROR` | 1 | `77.46 ms` | `79.28` | `87.13` | `63.13` | `88.80` | `7.59` | `12.85 req/s` |
| `ERROR` | 2 | `73.46 ms` | `73.63` | `82.94` | `63.92` | `90.67` | `5.32` | `13.56 req/s` |
| `ERROR` | 3 | `69.82 ms` | `69.80` | `73.24` | `64.06` | `75.93` | `2.46` | `14.28 req/s` |
| `ERROR` | 4 | `89.98 ms` | `90.85` | `95.07` | `83.23` | `95.38` | `3.72` | `11.07 req/s` |
| `ERROR` | 5 | `70.56 ms` | `70.64` | - | `62.72` | `79.51` | `3.59` | `14.10 req/s` |
| `ERROR` | 6 | `79.24 ms` | `82.72` | - | `67.60` | `91.59` | `7.94` | `12.57 req/s` |

Aggregate over all `9` runs: mean `74.67 ms`, median `73.46 ms`, stdev
`6.89 ms`, range `67.84 - 89.98 ms`, all `30/30` completed.

**Log level has no measurable effect.** `ERROR` (mean `76.75`, n=6) came out
*higher* than `INFO` (mean `70.51`, n=3), which cannot be causal. At `INFO`
the server emits nothing per request — `561 B`/`13` lines at `ERROR` vs
`~23 KB` at `INFO`, all of it startup. Do not tune log level for performance.

### mstar, profiling on

Four consecutive runs against one server, GPU idle-cold at `44 C`, no throttle
flags, SM pinned at `1785 MHz` throughout.

| Run | Condition | JCT mean | median | p95 | std | min | max | Throughput |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3a | first run after launch | `70.02 ms` | `69.53` | `78.01` | `4.08` | `64.26` | `82.56` | `14.23 req/s` |
| 3b | back-to-back | `88.20 ms` | `88.05` | `93.88` | `3.15` | `82.40` | `95.20` | `11.30 req/s` |
| 3c | back-to-back | `89.37 ms` | `89.36` | `94.71` | `2.75` | `84.34` | `95.86` | `11.15 req/s` |
| 3d | after `270 s` idle | `88.67 ms` | `88.91` | `93.88` | `3.43` | `80.82` | `96.78` | `11.23 req/s` |

Steady state is `88.75 ms` (mean of 3b/3c/3d, which agree to `1.16 ms`). Run
3a is a **cold-start artifact** — discard the first benchmark after a server
launch; see [Measurement Hazards](#measurement-hazards).

### openpi reference

Same 30 requests, exported from mstar's `DROIDDataset` to
`/tmp/droid_requests_30.json` and replayed in-process in the openpi repo, 10
warmup + 30 timed, sequential.

| Mode | JCT mean | median | std | p95 | internal mean | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| Non-compiled | `48.37 ms` | `48.48` | `0.48` | `48.93` | `30.86 ms` | `18.33 req/s` |
| Compiled | `47.47 ms` | `47.59` | `0.41` | `47.85` | `29.66 ms` | `18.66 req/s` |

torch compile buys `1.02x` on JCT and `1.04x` on internal compute — a weak,
non-decisive effect. Use the **non-compiled** row as the reference, since it is
the like-for-like arm and the compile gain is smaller than session-to-session
drift.

### Head-to-head

| Metric | mstar (prof off) | mstar (prof on) | openpi | Best ratio |
|---|---:|---:|---:|---:|
| JCT mean | `74.67 ms` | `88.75 ms` | `48.37 ms` | `1.54x` slower |
| Model compute | - | `65.87 ms` | `30.86 ms` | `2.13x` slower |
| GPU kernel busy | `34.5 ms` | - | `30.86 ms` | `1.12x` slower |
| Throughput | `~13.4 req/s` | `~11.2 req/s` | `18.33 req/s` | `0.73x` |

Use `1.54x`. The `1.83x` / `1.94x` figures in earlier revisions were
profiling-on comparisons against a profiling-off-equivalent openpi and
overstate the gap.

Two asymmetries that remain in mstar's disfavour and are **not** corrected for:
mstar's JCT is end-to-end HTTP and includes multipart upload, PNG decode and
resize (`~13 ms`), while openpi's harness calls `policy.infer()` in-process on
already-decoded uint8 arrays. Subtract `~13 ms` from mstar for a compute-only
comparison. Conversely, openpi's own run-to-run spread is `0.48 ms` stdev
against mstar's `22 ms` range, so openpi's number is the more trustworthy of
the two.

## Latency Breakdown

Source: mstar's built-in per-request profiler (`--log-stats-file`), rendered by
`mstar/profile/display.py`. Numbers below are the run-3c steady-state series;
the 2026-08-08 run 2 independently reproduced them to within `~5 %`.

### Timeline

| Stage | Mean |
|---|---:|
| recv → preprocess | `13.24 ms` |
| preprocess → conductor ingest | `1.04 ms` |
| **conductor ingest → done (model compute)** | **`65.87 ms`** |
| done → first chunk | `1.67 ms` |
| first chunk → last chunk | `0.00 ms` |
| last chunk → finish | `2.13 ms` |
| **total (server-side)** | **`~87 ms`** |

`first chunk → last chunk` is `0` because pi0.5 emits the whole action chunk as
a single unit — there is no streaming leg. Tensor transport is negligible:
3 images at 2.0 MiB move in `~1.5 ms`, the 1.9 KiB action output in `~0.2 ms`.

Take the breakdown from the **last 30** profile blocks only. The stats file
holds `43`; the parser's default slice of `40` folds warmup back in. Some
stages report `n=24` because 6 blocks emit an alternate label set
(`conductor ingest -> first chunk`), consistent with the same compute cost.

### Graph timings

`n` is executions per request; `fwd/exec` is the per-execution forward span.

| Node | Walk | execs/req | fwd/exec mean | fwd/exec min | total mean |
|---|---|---:|---:|---:|---:|
| `vit_encoder` | prefill | 1 | `6.28 ms` | `6.27 ms` | `6.28 ms` |
| `LLM` | prefill | 1 | `7.77 ms` | `7.73 ms` | `7.77 ms` |
| `LLM` | action_gen | **10** | `3.71 ms` | `3.08 ms` | `52.48 ms` |

**`action_gen` is `~79 %` of the compute budget** (`52.48` of `65.87 ms`).
Everything worth optimizing is in that row.

### How the breakdown is measured

- Timing is **pure `time.perf_counter()`**. No CUDA events —
  `grep elapsed_time mstar/` returns nothing.
- Checkpoints are stamped in `mstar/profile/format.py`; `display.py` sorts by
  actual timestamp rather than nominal order, because `last chunk` (api server)
  and `conductor done` genuinely race.
- Graph timings accumulate per `(node, graph_walk)` with `exec_count`
  (`mstar/profile/worker.py`), which is why 10 flow steps collapse into one
  `action_gen n=10` row.
- Fields: `all = end - start`, `fwd = fwd_end - fwd_start`,
  `pre = fwd_start - start`, `post = end - fwd_end`.

Interpretation rules:

- `fwd` measures **launch → GPU completion wall time, not kernel time**. It
  absorbs queueing and CPU launch gaps. Treat **min** as the signal (≈ true
  kernel time) and mean as an upper bound.
- `post` overlaps the next step under speculative scheduling, so
  `pre + fwd + post != all`, and summing walks will not exactly equal the
  conductor span.
- The profiler adds **no synchronization of its own**, so it does not change
  the *shape* of execution — only CPU cycles. It piggybacks on a sync that runs
  identically with profiling off.

## Root Cause: where the gap is

Three independent lines of evidence, all pointing at host-side serialization
around the flow-matching loop rather than at GPU code quality.

### 1. One Euler step per CUDA-graph replay

mstar's `action_gen` walk is a `Loop` with `max_iters=num_flow_steps`, so it
executes **one denoising step per graph replay — 10 replays per request** —
each paying preprocess, postprocess, and a blocking host sync. openpi wraps the
entire 10-step loop in `jax.lax.while_loop`, a single JIT'd dispatch with no
host round trip inside it.

At `~3.1 ms` of real GPU work per step, the per-step host overhead is a
first-order cost. This is the single largest structural difference between the
two systems and the primary optimization target.

The mstar graph for pi05: 2 nodes (`vit_encoder` STATELESS, `LLM` KV_CACHE);
2 walks (`prefill` Sequential, `action_gen` Loop). The prefix writes the KV
cache; the action expert reads it frozen and runs the Euler loop.

### 2. Two blocking host syncs per replay

`mstar/worker/worker.py:1688-1698` — unconditional, no config knob:

```python
# Wait for batch N's completion event before proceeding
# TODO: may need to refine this based on how it affects performance?
if torch.cuda.is_available() and batch_N.batch.node_objects:
    if output.completion_event is not None:
        output.completion_event.synchronize()
    else:
        torch.cuda.default_stream().synchronize()
```

`mstar/worker/worker.py:1715` calls `_prematerialize_for_check_stop(output)`,
which ends in `side.synchronize()` at `:1939`.

Both are gated on `torch.cuda.is_available()`, **not** on `enable_prof`, so
they run identically with profiling off. The first is a correctness
requirement (postprocess must not read output tensors before the GPU wrote
them). pi0.5 therefore pays **10 blocking CPU↔GPU round trips per request**.

Audited and ruled out as contributors: comm-layer syncs are already suppressed
via `skip_cuda_sync=True`; `cuda_graph_runner.py` syncs are capture-time only;
`utils/profiler.py`'s sync is reachable only via `range_push(synchronize=True)`,
which **0 of 102** call sites use; the sampling sync is dead code for pi05.
**The configuration is not at fault — these syncs are hardcoded.**

### 3. The kernels themselves are fine

From an nsys trace with `--cuda-graph-trace=node` over 40 requests:

| Measurement | Value |
|---|---:|
| GPU kernel busy time | `1380.9 ms` / 40 req = `34.5 ms/req` |
| kernels carrying a `graphId` | `180,800` of `200,400` (`90 %`) |
| distinct graphs / nodes | `5` / `1635` |
| eager (non-graph) kernel time | `29.5 ms` (`2.1 %` of GPU time) |

CUDA graphs and `torch.compile` are both fully enabled and working.
`cuda_graph_runner.py:613-620` wraps the captured forward in
`torch.compile(mode="max-autotune-no-cudagraphs", fullgraph=False,
dynamic=False)`, and `BasicBatchedCudaGraphConfig` defaults `compile=True`
(`cuda_graph_config.py:85`). Startup logs show `12` CUDA graphs + `1` codec
graph, `0` capture failures, and `2` `torch.compile applied` lines.

`34.5 ms/req` of GPU busy time against openpi's `30.86 ms` of total internal
compute is a `1.12x` gap on kernels — versus `1.54x` end to end. **The
remaining `~26 ms` is host-side.**

If you profile and do not see graph objects in the timeline, that is expected:
`--cuda-graph-trace=node` dissolves each replay into its constituent kernel
nodes. That is the setting you want for attribution.

## Measurement Hazards

Read this section before believing any number, including the ones above.

### Run-to-run variance dominates most effects

| Configuration | n | mean | spread |
|---|---:|---:|---:|
| profiling **on** | 3 | `88.75 ms` | `1.17 ms` |
| profiling **off** | 9 | `74.67 ms` | `22.14 ms` |

Profiling-off run `ERROR-4` reached `89.98 ms`, i.e. **above the entire
profiling-on series**. The distributions overlap. Profiling *on* is the tight
arm; profiling *off* is not — the opposite of what a fixed instrumentation cost
would produce.

Checked and **not** the explanation, during the `ERROR` series: GPU exclusive
(only the server `518 MiB` + worker `15666 MiB`);
`clocks_throttle_reasons.active = 0x0` with SM pinned at `1785 MHz`; power
`107 W` of `600 W`; host load `1.15`; temperature drifted only `57 -> 60 C`
and the slowest run sits between two fast ones, so it does not track
temperature monotonically. **Root cause not established.**

Rule: report profiling-off numbers as a **range over at least 6 runs**. Three
runs can land anywhere in a `20 ms` band.

### The first run after a server launch is not representative

Run 3a (`70.02 ms`) is `19 ms` faster than the 3b/3c/3d steady state, and the
`10` in-runner warmup requests do not remove the effect. Idling `270 s` before
3d did not reproduce it.

Confirmed **not** a config difference: same PID across 3a-3d (server never
restarted), all `13` graphs captured before the first request,
`num_requests`/`num_warmup`/`profiling_type`/`model` identical, output shape
`(480,)` float32 in every run. Only `--output-dir` differed. Action *values*
differ run to run because flow matching starts from unseeded noise.

The entire delta lands on `action_gen`; both prefill nodes are unchanged:

| Node | 3a (fast) | 3c (steady) | Delta |
|---|---:|---:|---:|
| `vit_encoder` prefill fwd | `6.14 ms` | `6.28 ms` | `+2 %` |
| `LLM` prefill fwd | `7.63 ms` | `7.77 ms` | `+2 %` |
| `action_gen` fwd per step | `2.47 ms` | `3.71 ms` | `+50 %` |
| model compute | `50.14 ms` | `65.87 ms` | `+31 %` |

Two hypotheses remain open, and 3d could not discriminate between them because
its pre-run temperature was `58 C`, not the `44 C` 3a started from (the GPU
only decays to `~58 C` at idle with the model resident):

- **H1, first-run-after-launch:** process-level state (allocator, scheduler,
  speculative `plan_executor` thread) is favourable until it warms.
- **H2, thermal:** `44 C` genuinely differs from `55-58 C` in a way the
  reported SM clock does not capture.

To discriminate: stop the server, let the device fall to `~44 C`, relaunch, run
twice. If only the first run is fast, H1 holds; if both are fast, H2.

The affected node is the one dominated by many small sequential kernels across
10 flow steps, so it is the most sensitive to per-launch overhead — consistent
with the `action_gen` root cause above.

### Profiler overhead has no defensible single number

Difference of means gives `88.75 - 74.67 = 14.08 ms` (`19 %`). Indicative only:
the arms have very unequal variance (`1.17` vs `22.14 ms`), unequal and small n
(`3` vs `9`), and overlapping distributions. The estimate already moved from
`20.2 ms` to `14.1 ms` when the profiling-off sample grew from 2 runs to 9. It
will move again.

Superseded estimates, listed so they are not re-cited: `~9.3 ms` (2026-08-06)
and `~20.2 ms` (2026-08-10, first two runs only).

To get a stable number, run `10+` **interleaved** on/off runs against one
server and compare medians — alternation cancels the slow drift. Not yet done.

### Practical rules

- Discard the first benchmark after a server launch.
- Use `>=6` runs for profiling-off, `>=3` for profiling-on, and report ranges.
- Keep `--log-stats-file` for breakdown diagnosis only. Its relative numbers
  are internally consistent and unusually stable; its absolute JCT is inflated
  by an amount this data cannot pin down.
- Never compare a profiling-on mstar number against an openpi number.
- If a change appears to give a large speedup, confirm it is not simply a
  first-run measurement.

## Known Issues

1. **Tokenizer unavailable — semantics only, latency-neutral.**
   `google/paligemma-3b-pt-224` is gated on HF and returns `403` via the
   configured `hf-mirror.com` endpoint; `lerobot/pi05_base` has no `model_type`
   in `config.json`. The server runs with `self.tokenizer is None`, falling
   back to raw UTF-8 byte tokens, which also drops `robot_state` from the
   prompt. This changes prompt **semantics**, not latency:
   `_get_padded_num_tokens` snaps any count in `(512, 1024]` to the same
   captured `1024` bucket, and both the byte-token and real-token prompts land
   in that bucket. Constant across every run in this document. Rebuildable
   offline from `/home/cong/.cache/openpi/big_vision/paligemma_tokenizer.model`.

2. **`tasks.parquet` warning — semantics only.**
   `[warn] could not load tasks.parquet: 'task'` — in `lerobot/droid_100` the
   instruction is the parquet **index**, not a `task` column, so every episode
   falls back to `prompt="manipulate the object"`
   (`benchmark/dataset.py:877`). Affects both systems equally, since the same
   exported requests feed openpi.

3. **Client-side tokenizer warning is inert.** The runner warns that
   `physical-intelligence/pi0.5` could not be loaded for ITL normalization.
   Harmless for pi05: `benchmark/request.py:316-318` returns early when there
   are no text chunks, and pi05 emits none.

4. **`ninja` must be installed** in the `mstar` env, or every FlashInfer JIT
   CUDA-graph capture fails and the model silently runs eager. Verify
   `grep -c "Failed to capture CUDA graph"` is `0`.

5. **Misleading comment**, worth fixing: `kv_cache_engine.py:396-398` says
   "torch.compile applied after CUDA graph capture so compiled kernels are
   baked into the graphs" immediately before `self._compile_submodules()`. That
   call compiles the *eager fallback* paths; the graph-baked compile happens in
   `cuda_graph_runner.py:613`. Self-contradictory as written.

## Profiling with Nsight

`nsys profile` **kills the server** at `--duration` expiry (`--kill` defaults
to sigterm, and `--kill none` does not help — empirically disproved). Use the
launch/start/stop split instead:

```bash
nsys launch --session-new=pi05 --trace=cuda,nvtx,osrt \
  --cuda-graph-trace=node --trace-fork-before-exec=true \
  python -m mstar.api_server.entrypoint ... --enable-nvtx
# wait for readiness, run one warm benchmark, then:
nsys start --session=pi05 -o $OUT/pi05 --force-overwrite true --sample=none
# run the traced benchmark, then:
nsys stop --session=pi05
```

- `-o` and `--sample` are rejected by `launch` and must go on `start`.
- `--enable-nvtx` exists on the `api_server` entrypoint
  (`entrypoint.py:824`) but is **not** forwarded by `mstar serve`, so trace
  runs must invoke the entrypoint module directly.
- NVTX adds no synchronization: `utils/profiler.py:11-29` defines
  `range_push(name, *, synchronize: bool = False)` and no call site overrides
  the default.
- If finalize hangs with a defunct `nsys-launcher` child (and `nsys stop`
  replies "Collection stop is not allowed in this state"), use
  `kill -INT <nsys pid>`.
- `sqlite3` CLI is not installed on this box; query the report DB with the
  `sqlite3` module under `/home/cong/miniforge3/envs/mstar/bin/python`. When
  joining NVTX ranges, use `COALESCE(r.text, s.value)` — joining `StringIds` on
  `textId` alone returns nothing.

## Artifacts

- `perf_artifacts/results/mstar_noprof_run{1,2,3}.json` — profiling off, `INFO`
- `perf_artifacts/results/mstar_noprof_quiet_run{1..6}.json` — profiling off, `ERROR`
- `perf_artifacts/scripts/` — launch, benchmark and nsys helper scripts

Compare two result sets with:

```bash
PYTHONPATH=/home/cong/repo/mstar python benchmark/compare_robotics.py \
  --label-a "mstar"  --json-a <mstar results.json> \
  --label-b "openpi" --json-b <openpi results.json>
```

## Open Work

- Add request-level `camera_mask` to the mstar pi05 path for strict parity with
  openpi's original 2-real-image DROID contract.
- Batch the flow-matching loop into a single graph replay (or otherwise remove
  the 10 per-request host round trips) — the primary perf opportunity.
- `10+` interleaved profiling on/off runs to pin the profiler overhead.
- `num_flow_steps` sweep (`1/2/5/10/20`) to confirm the per-step cost model.
- Discriminate H1 vs H2 for the cold-start artifact.
- Rebuild the PaliGemma tokenizer offline so prompt semantics are correct.
- Fix the misleading comment at `kv_cache_engine.py:397`.

## Appendix: Superseded Measurements

Kept only so they are not re-derived or re-cited. **Do not use these numbers.**

| Date | Run | Result | Why superseded |
|---|---|---:|---|
| 2026-08-06 | mstar, profiling on | `124.3 ms` mean | Shared GPU — a second tenant (`/home/edgeai/myqi/.venv`, port 8123) held 15.8 GB on the same device. Per-request JCT swung `72-175 ms`; p95 came out *higher* for the faster arm. Tails from that box are meaningless. |
| 2026-08-06 | mstar, profiling off | `115.0 ms` mean | Same shared GPU. |
| 2026-08-06 | profiler overhead | `+9.3 ms (+8 %)` | Single on/off pair on a contended box. See [Profiler overhead](#profiler-overhead-has-no-defensible-single-number). |
| 2026-08-07 | mstar | `135.5 ms` mean | H200 in `sw_thermal_slowdown: Active` at `86 C`, drawing `131 W` of `600 W`. |
| 2026-08-07 | openpi non-compiled | `95.93 ms` mean | Same thermally-degraded session; the 2026-08-08 rerun on the cooled GPU gave `48.37 ms`. |
| 2026-08-07 | openpi compiled | `91.91 ms` mean | Same. Cooled rerun gave `47.47 ms`. |
| 2026-08-08 | mstar cooled, run 1 | `84.06 ms` mean | First run after launch — the cold-start artifact. |
| 2026-08-08 | mstar cooled, run 2 | `93.70 ms` mean | Superseded by the cleaner run-3 series (`88.75 ms` steady) at `44 C` start. Its breakdown (`69.17 ms` compute, `3.81 ms/step`) corroborates run 3c to within `~5 %`. |
| 2026-08-08 | "thermal is ruled out" | claim | Withdrawn. Run 3d started at `58 C`, not `44 C`, so it was a warm-to-warm comparison and could not discriminate H1 from H2. |
| 2026-08-08 | "`2.3x` action_gen mean/min spread is a CUDA-graph replay bug" | claim | Withdrawn — it was thermal. On the cool GPU the spread collapses to `1.3x`. Nothing to fix. |
| 2026-08-08 | "server hangs without `--log-stats-file`" | claim | Withdrawn. Nine consecutive profiling-off runs across two launches all completed `30/30`. The hang was situational and did not reproduce. |
| 2026-08-08 | inferred profiling-off JCT `~85 ms` | inference | Superseded by direct measurement: `74.67 ms` over 9 runs. |
| 2026-08-08 | mstar vs openpi `1.83x` / `1.94x` | ratio | Profiling-on mstar vs profiling-off-equivalent openpi. Use `1.54x`. |
| 2026-08-10 | profiler overhead `~20.2 ms` | estimate | Based on the first 2 profiling-off runs only; moved to `14.08 ms` at n=9. |
| — | tokenizer-depends-on-cwd workaround | procedure | A local dir at `/tmp/mstar_run/google/paligemma-3b-pt-224` once made transformers treat it as a local path, making the launch cwd-sensitive. No longer used; the server now runs tokenizer-less in every arm, which is latency-neutral. See Known Issues #1. |
| — | black-dummy-3rd-image parity mode | procedure | Superseded by extending openpi's DROID adapter to accept `observation/exterior_image_2_left`, so both systems now feed 3 real cameras. |
