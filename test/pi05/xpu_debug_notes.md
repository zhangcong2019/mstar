# Pi0.5 XPU Debug Notes

Working notes for tracking down incorrect Pi0.5 output on the XPU backend.
All line references are against mstar `main` @ 95f793c0.

## 0. Context

- The XPU backend is **not** in `/home/cong/repo/mstar` — no `xpu` hits in
  `mstar/`, tests, configs, or uncommitted files; no XPU branch on `main`.
  These notes describe what the CUDA reference path does so the XPU port can
  be diffed against it.
- Pi0.5 output is **stochastic** — a flow-matching denoise of an initial
  `[50, 32]` noise tensor. Any value comparison is meaningless unless both
  sides use identical noise. See §5.

## 1. Prime suspects (ranked)

Ordered by likelihood. All are *silent wrongness* — no crash, just bad numbers.

### S1. `autocast("cuda", enabled=False)` is a no-op under XPU autocast  ← top candidate

`mstar/model/pi05/submodules.py:203` and `:225`

```python
@torch.amp.autocast("cuda", enabled=False)
def forward(...):          # and forward_batched
```

Autocast state is **per-device-type**. Disabling `"cuda"` autocast does nothing
to an active `"xpu"` autocast. These decorators exist to force SigLIP into fp32,
matching lerobot's `to_bfloat16_for_selected_params`, which keeps
`vision_tower` + `multi_modal_projector` in float32.

Failure mode: vision tower silently runs bf16 where the reference runs fp32
→ wrong image embeddings → wrong everything downstream.
Signature: **probe Stage 1 diverges.**

Check: does the XPU path wrap forward in `torch.amp.autocast("xpu")`? If so,
these guards need a device-type-aware equivalent.

### S2. `run_rms_norm` has no non-CUDA fallback

`mstar/utils/flashinfer_utils.py:26-50`

- Calls `flashinfer.norm.rmsnorm` unconditionally (no `is_cuda` guard).
- Line 36 reads `torch.get_autocast_dtype("cuda")` — wrong device's autocast
  dtype under XPU.
- Casts fp32 → bf16 when autocast is off (line 38-40).

Whatever replaced this on XPU: **verify Gemma mode**. Gemma RMSNorm multiplies
by `(1 + weight)`, not `weight`. Classic silent-wrongness port bug.
See `gemma_mode` flag in `mstar/model/components/norm.py:35`.

### S3. Kernels that silently degrade (probably NOT the bug — use to rule out)

Both gate on `not x.is_cuda` and fall back to eager, so on XPU they take a
correct-but-slow path:

- `mstar/utils/adarms_norm.py:105` — `adarms_norm_fused`
- `mstar/model/pi05/kernels/image_normalize.py:86`

Same pattern also at `mstar/model/components/moe.py:197`. Worth auditing as a
set — each had to be ported independently.

### S4. Other CUDA-hardcoded sites to audit

```
mstar/utils/flashinfer_utils.py:36      get_autocast_dtype("cuda")
mstar/engine/cuda_graph_runner.py:636,648,2538,2545   autocast("cuda", enabled=True)
mstar/utils/sampling.py:825             torch.cuda.is_available() and device.type == "cuda"
mstar/worker/worker.py:145,1172,1927    device.type == "cuda" branches
```

## 2. Debug procedure

**Primary tool: `test/pi05/probe_mstar_vs_lerobot.py`** (needs porting to XPU).

Why this one: it *bisects* rather than just detecting. Skips HTTP, skips the
FlashInfer paged cache, uses a `MockCacheHandle` with pure-torch HF Gemma RoPE.
Already takes `--device` / `--dtype`. Run lerobot reference in fp32 on CPU/CUDA
while mstar runs XPU.

```
python test/pi05/probe_mstar_vs_lerobot.py --dtype float32 --tol 1e-3
```

Run fp32 **first** to eliminate precision as a variable. If it still diverges,
it's a logic/kernel bug, not numerics.

### Stage → suspect mapping

| First stage to diverge | Look at |
|---|---|
| 1. ViT image embeddings | **S1** (autocast/fp32), image preprocessing, SigLIP |
| 2. Prefill prefix embeddings | Tokenizer, state embedding, `embed_prefix` layout |
| 3. First-step velocity | **S2** (RMSNorm/adaRMS), RoPE, attention, time MLP |
| 4. Final trajectory only (3 clean) | Flow-matching Euler loop, KV accumulation across denoise steps |

**Secondary: `test/modular/test_pi05_reference_equivalence.py`** — port second.
Fast unit guard with a vanilla-torch openpi reference inline. Note ~1/3 of its
cases test FlashInfer specifically and are meaningless on XPU
(`test_flashinfer_rope_*`, `test_flashinfer_paged_prefill_*`).

**Final gate: `test/pi05/compare_with_lerobot.py`** — once components are clean.
The diff happens over HTTP + numpy, so it's device-agnostic on the comparison
side. Needs a running server.

Not useful here: `test/integration/test_pi05_real_weights.py` (CUDA-gated,
validates lerobot↔mstar math you haven't changed).

## 3. The five accuracy tests — inventory

Full reference for what exists. §2 says which to use; this says what each one
actually is. **All five assume CUDA + FlashInfer and need porting for XPU.**
All compare against **lerobot**, never openpi directly — Pi0.5 weights ship
JAX/Flax-only from openpi, so there is no in-repo path that loads openpi and
diffs it (#4 compares against a hand-port of openpi's formulas).

| # | Test | Server? | Real weights? | Scope | Pass bar |
|---|---|---|---|---|---|
| 1 | `test/pi05/compare_with_lerobot.py` | yes | lerobot | Full E2E incl. HTTP | 0.2 max-abs |
| 2 | `test/pi05/probe_mstar_vs_lerobot.py` | no | lerobot + mstar ckpt | 4 stages, in-process | 1e-3 per stage |
| 3 | `test/integration/test_pi05_real_weights.py` | no | lerobot | Expert math, fp32 | 5e-4 max-abs |
| 4 | `test/modular/test_pi05_reference_equivalence.py` | no | no (random init) | Formulas + kernels | 1e-6 → 5e-2 |
| 5 | `test/scratch/` ×3 | no | lerobot | Single components | printed PASS/FAIL |

### 1. `compare_with_lerobot.py` — served-path E2E

- **In**: 3 deterministic 224×224 PNGs, fixed prompt, fixed state, pinned
  `--request-id`. Plus `--tolerance` (default 0.2), `--device`, `--save-images-to`.
- **Out**: exit code 0/1 + report — action shape, max/mean abs delta, max/mean
  rel error, first & last step (8 dims) side-by-side with diffs, top-5 worst
  action dims, PASS/FAIL.
- **How it stays honest**: recomputes the server's noise from the pinned
  request_id via the md5 seed (§5), then hands that exact noise to
  `PI05Policy.sample_actions`.
- **Use**: the single number that says "the deployed server is correct."
  Tolerance is loose because bf16 + FlashInfer paged KV are in the path.

### 2. `probe_mstar_vs_lerobot.py` — stage localizer  ← primary tool for XPU

- **In**: `--device`, `--seed` (12345), `--dtype` (float32|bfloat16), `--text`,
  `--tol` (1e-3). Loads `Pi05Model` in-process via the production
  `load_lerobot_pi05_into_model` remapper. No HTTP, no paged cache.
- **Out**: per-stage summary stats + divergence flags — ① ViT per-camera
  embeddings, ② prefill `prefix_embs`, ③ first-step velocity, ④ final 50-step
  trajectory.
- **Use**: answers "components or server-only path?" Runs fp32 to remove bf16 as
  a variable. See the stage→suspect table in §2.

### 3. `test_pi05_real_weights.py` — strongest correctness evidence

- **In**: real `lerobot/pi05_base` (4.1B, gemma_300m expert), deterministic
  images/tokens/noise. Auto-skips without CUDA, lerobot, or a cached checkpoint
  (won't trigger a 14 GB download in CI).
- **Out**: 5 pytest cases — action expert, PaliGemma+expert, full stack,
  remapper-loaded model, AREEngine real-weight load. Asserts max abs delta
  < 5e-4, mean rel err < 2e-2 (`:379-380`).
- **Design note**: uses a `MockCacheHandle` holding the prefix KV instead of
  FlashInfer — deliberately isolates expert *math* from cache infrastructure
  (which #4 validates separately).

### 4. `test_pi05_reference_equivalence.py` — formula/kernel units

- **In**: nothing external — tiny random-init configs (hidden 32, 1–2 layers),
  openpi's math re-implemented inline as vanilla torch. CUDA-only cases marked skip.
- **Out**: 12 pytest cases. Exact (`torch.equal`) for SigLIP features and
  letterbox preprocessing; 1e-6 for time MLP / gated residual / Euler step; 1e-4
  sincos; 1e-2–5e-2 for bf16 paths (adaRMS, expert layer, 2-layer stack w/ prefix
  KV, FlashInfer RoPE vs HF Gemma, FlashInfer paged prefill vs SDPA).
- **Use**: fastest guard, runs anywhere. Catches formula-level regressions before
  they reach a checkpoint.

### 5. `test/scratch/` — three ad-hoc diagnostics

| Script | In | Out |
|---|---|---|
| `compare_pi05_components.py` | real lerobot weights, `timestep=0.7` | Test 1 `Pi05TimeMLP` (PASS < 1e-4), Test 2 adaRMS out+gate (PASS < 1e-3) |
| `compare_pi05_action_expert.py` | real weights, seed 0, fp32 | Full denoise loop diff — max/mean abs, max/mean rel, PASS < 1e-3, first-8 values both sides |
| `run_pi05_reference.py` | seed 0, 3 images, random tokens | Writes `test/scratch/pi05_reference_dump/reference_io.pt` — inputs, intermediates, outputs |

**Use**: bisecting a specific component, or — for `run_pi05_reference.py` —
shipping tensors between environments (see §5).

## 4. Reference tolerances (CUDA path)

Use these as the bar for "XPU is as correct as CUDA":

| Path | Max abs delta |
|---|---|
| In-process fp32 (action expert, real weights) | **5e-4** (mean rel err 2e-2) |
| Full stack fp32 | 1e-2 (mean rel err 5e-2) |
| Served path (bf16 + FlashInfer paged KV) | **0.2** |
| bf16 component-level | 1e-2 – 5e-2 |
| SigLIP features, letterbox preprocessing | bit-exact (`torch.equal`) |

## 5. Noise determinism (required for any value comparison)

- `mstar/conductor/conductor.py:52-64` — `_req_id_to_seed` uses **md5**, not
  Python's salted `hash`, so a client can pin `request_id` and recompute the
  server's exact noise offline.
- `mstar/conductor/conductor.py:666-667` — or bypass entirely with
  `model_kwargs={"seed": <int>}`.
- `test/scratch/run_pi05_reference.py` dumps inputs/intermediates/outputs to
  `test/scratch/pi05_reference_dump/reference_io.pt` — the vehicle for shipping
  tensors between environments.

## 6. Gotchas

- The conda `mstar` env exports `HOST=x86_64-conda-linux-gnu`, and
  `test/pi05/_env.py:34` reads `HOST` with no `.env` present → scripts POST to a
  bogus hostname and 504. Pass `HOST=127.0.0.1` explicitly or add
  `test/pi05/.env`.
- `pkill` on `mstar serve` leaves orphaned multiprocessing workers + an inductor
  compile pool holding GPU memory. Kill the children explicitly and verify with
  `nvidia-smi`.
- `configs/pi05.yaml` → `[50, 32]` output. `configs/pi05_droid.yaml` overrides
  `action_horizon: 15` → `[15, 32]`. `action_horizon`/`action_dim` are baked into
  CUDA graph captures at server-init time, never per-request
  (`mstar/model/pi05/submodules.py:325-329`).

## 7. Open questions for the XPU port

1. Where does the XPU backend code live? (different checkout / unfetched branch /
   `vllm-omni`?)
2. Does it wrap forward in `torch.amp.autocast("xpu")`? → determines whether S1 fires.
3. What replaced FlashInfer's attention and `rmsnorm`?
