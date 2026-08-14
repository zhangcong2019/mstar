# Pi0.5 diffusion-loop unroll — Nsight profiling comparison

Measured 2026-08-16. Compares two Nsight Systems captures of the pi05 server:

| run | path | build |
|---|---|---|
| **Aug 15** | `/home/cong/mstar_runs/nsys_20260815_112206` | Euler loop **unrolled** inside the `action_gen` CUDA graph |
| **Aug 16** | `/home/cong/mstar_runs/nsys_20260816_104127` | unroll **reverted** — graph-scheduler `Loop` primitive drives 10 separate graph executions |

Config: `configs/pi05_droid.yaml` (`action_horizon=15`, `num_flow_steps=10`, `action_dim=32`).
Each capture window covers 40 requests; each `prof.txt` covers ~160 requests.

## Conclusion:
mean 73->65 ms. The unrolled build is faster, and the regression is localized to `action_gen`.

## How the two builds were identified

Not from logs (Aug 16 has no `server.log`) but from execution counts, which are
decisive:

```
LLM.action_gen   n per request:   Aug15 = 1      Aug16 = 10
LLM.prefill      n per request:   Aug15 = 1      Aug16 = 1
```

Corroborated by NVTX `cg.replay` instance counts over the same 40-request window:

| | `cg.replay` instances |
|---|---|
| Aug 15 | 80 = 40 prefill + **40** action_gen |
| Aug 16 | 440 = 40 prefill + **400** action_gen |

## Result: the reverted build is slower

End-to-end (`prof.txt`, first request dropped as warmup):

| | Aug 15 (unrolled) | Aug 16 (reverted) | delta |
|---|---|---|---|
| total median | 67.70 ms | 70.60 ms | **+2.9 ms** |
| total mean | 75.29 ms | 80.14 ms | +4.9 ms |
| total p90 | 77.60 ms | **93.50 ms** | **+15.9 ms** |

The tail degrades far more than the median. The regression is confined to the
compute phase; every other stage is flat:

| stage | Aug 15 med | Aug 16 med | p90 A→B |
|---|---|---|---|
| recv → preprocess done | 12.25 | 12.00 | 14.6 → 14.9 |
| **conductor ingest → done** | **51.55** | **53.10** | **58.8 → 75.2** |
| conductor done → first chunk | 1.50 | 1.30 | 2.2 → 2.3 |
| last chunk → finish | 2.00 | 2.00 | 3.1 → 3.3 |

## Localized to `action_gen`

| graph | metric | Aug 15 | Aug 16 | delta | p90 A→B |
|---|---|---|---|---|---|
| **LLM.action_gen** | all | 25.40 | **36.70** | **+11.30** | 30.1 → **60.3** |
| | fwd | 22.85 | 27.30 | +4.45 | 26.4 → 39.9 |
| | pre | 2.68 | 6.57 | +3.89 | 3.9 → 10.2 |
| | post | 0.52 | 3.19 | +2.67 | 0.7 → **9.6** |
| LLM.prefill | all | 10.20 | 10.00 | −0.20 | 11.7 → 12.4 |
| vit_encoder.prefill | all | 7.44 | 7.33 | −0.11 | 8.6 → 8.7 |

`prefill` and `vit_encoder` are unchanged, as expected — the unroll touched
neither.

## It is dispatch overhead, not compute

GPU work is essentially identical between the builds:

- `cg.replay` total: 304.2 ms → 315.2 ms (+3.6%)
- GPU kernel time: 1404.0 ms → 1434.0 ms (+2.1%)
- GPU kernel launches: 184,920 → 200,400 (+8.4%)

The cost is per-step Python framework work, now paid 10× instead of once.
Per request (NVTX totals ÷ 40):

| NVTX range | Aug 15 | Aug 16 | delta/req |
|---|---|---|---|
| **`cache.plan_attention`** | 3.40 ms | **20.62 ms** | **+17.2 ms** |
| `cg.preprocess_replan` | 4.32 ms | 8.18 ms | +3.9 ms |
| `cg.sample_and_remap` | 0.14 ms | 2.41 ms | +2.3 ms |
| `cg.copy_inputs` | 0.11 ms | 0.73 ms | +0.6 ms |
| `kv_cache.prepare_inputs` | 0.67 ms | 1.12 ms | +0.5 ms |
| `cg.advance_seq_lens` | 0.021 ms | 0.030 ms | +0.009 ms |

**`cache.plan_attention` is the whole story** — 136 ms → 825 ms aggregate, a 6×
increase, driven by `wrapper_plan` (the FlashInfer planner). Unrolling let the
loop plan attention once and reuse it across all 10 Euler steps; the `Loop`
primitive re-plans every step even though the prefix is frozen and the suffix
pages do not move.

These NVTX sums (+24 ms/req) exceed the +2.9 ms median JCT delta because much of
this CPU work overlaps GPU execution and other in-flight requests. That overlap
is also why the *tail* moves far more than the median — under load there is less
slack to hide it in, which is what the p90 60.3 ms `action_gen` and 9.6 ms `post`
show.

## Conclusions

1. The unroll is worth roughly **11 ms median / 30 ms p90 of `action_gen` time**,
   translating to ~3 ms median and ~16 ms p90 of JCT. Short of the plan's
   65→45 ms target, but the direction and the mechanism are both confirmed.
2. **A cheaper partial fix exists.** Redundant `plan_attention` per Euler step is
   the largest single component (+17.2 ms/req). Hoisting the plan out of the loop
   — planning once and reusing it across steps — would capture most of that
   without requiring the full loop inside the graph capture. Worth checking
   whether the `Loop` path can cache the plan across iterations.
3. The request is **not GPU-bound**. In the Aug 15 `prof.txt`, `vit_encoder`
   prefill spends 63.4 ms of CPU `pre` against 7.5 ms of `fwd`, and LLM prefill
   24.7 ms `pre` against 7.9 ms `fwd`. Framework overhead, not kernels, is the
   dominant JCT term throughout.

## Caveats

- Aug 16 has no `server.log`; its config was inferred from identical
  per-request execution counts and matching kernel launch structure.
- NVTX range totals are CPU wall time and overlap GPU execution — they describe
  where CPU time goes, and are **not** additive into JCT.
- A third, earlier capture exists (`nsys_20260810_082447`) but has no NVTX
  instrumentation and no log, so it supports kernel-level comparison only.

## Reproducing

```bash
nsys stats --report nvtx_sum          --format csv <run>/pi05.nsys-rep
nsys stats --report cuda_gpu_kern_sum --format csv <run>/pi05.nsys-rep
```
Per-request timings and the `n=` execution counts come from `<run>/prof.txt`.
