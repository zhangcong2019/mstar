# Pi0.5 flow-matching loop: how M* runs it, and how openpi differs

Source read: `mstar/model/pi05/` + `openpi/src/openpi/models/pi0.py`, 2026-08-10.
Performance numbers are quoted from [`test/pi05/perf_pi05_droid.md`](../test/pi05/perf_pi05_droid.md);
this document explains *why* those numbers look the way they do.

## Conclusion

M\* expresses Pi0.5's 10-step Euler flow-matching denoiser as a **`Loop` graph
primitive**, so each denoising step is an independent node scheduling event —
10 CUDA-graph replays per request, each paying preprocess, postprocess, and two
blocking host syncs. openpi wraps the whole loop in **`jax.lax.while_loop`**
inside a single JIT'd dispatch, with no host round trip between steps.

That is the single largest structural difference between the two systems, and
it accounts for essentially the entire end-to-end gap:

| | mstar | openpi | ratio |
|---|---:|---:|---:|
| JCT mean | 74.67 ms | 48.37 ms | **1.54× slower** |
| GPU kernel busy | 34.5 ms | 30.86 ms | 1.12× slower |

The kernels are fine. `~26 ms` of the `~26 ms` gap is host-side serialization
around the loop.

**The `Loop` primitive buys Pi0.5 nothing dynamic.** LLM decode needs it —
EOS can terminate early, sequence length grows per step. Flow matching is a
fixed step count, fixed shape, no data-dependent branch. Exposing it to the
scheduler is pure scheduling tax.

---

## 1. What M\* declares

[`mstar/model/pi05/pi05_model.py:398-452`](../mstar/model/pi05/pi05_model.py#L398-L452) —
two nodes, two walks, both node groups on rank 0
([`configs/pi05.yaml`](../configs/pi05.yaml)):

```python
prefill = Sequential([
    GraphNode("vit_encoder", ["image_inputs"], [GraphEdge("LLM", "img_emb")]),
    GraphNode("LLM", ["img_emb", "text_inputs"], outputs=[]),   # writes KV cache only
])

action_gen = Loop(
    section=GraphNode(
        name="LLM",
        input_names=["noisy_actions", "timestep_index"],
        outputs=[                                     # two self-edges (loop-back)
            GraphEdge(next_node="LLM", name="noisy_actions"),
            GraphEdge(next_node="LLM", name="timestep_index"),
        ],
    ),
    max_iters=self.config.num_flow_steps,             # 10
    outputs=[GraphEdge(EMIT_TO_CLIENT, "noisy_actions",
                       output_modality="action", persist=True)],
)
```

Engine types: `vit_encoder` → `STATELESS`, `LLM` → `KV_CACHE`. The single `LLM`
node is the PaliGemma prefix expert *and* the action expert in one submodule,
dispatching on `graph_walk`.

The conductor's state machine
([`pi05_model.py:553-583`](../mstar/model/pi05/pi05_model.py#L553-L583)) has
exactly two hops: `prefill → action_gen` (no inputs — noise is sampled
worker-side) and `action_gen → request_done=True`. **The conductor never sees
the 10 iterations**; the loop is driven entirely by the worker's
`LoopStateRegistry`.

## 2. What one iteration costs

Every iteration traverses the full worker scheduling stack:

| Stage | Location | Work |
|---|---|---|
| `prepare_inputs` | [`submodules.py:505-531`](../mstar/model/pi05/submodules.py#L505-L531) | first entry: `torch.randn(horizon, action_dim, generator=manual_seed(fwd_info.random_seed))`, `ts=0`; afterwards read the loop-back edges |
| `preprocess` | [`submodules.py:568-609`](../mstar/model/pi05/submodules.py#L568-L609) | `plan_attention(is_causal=False, write_store=False)` + `plan_rope`; `torch.cat` across requests |
| `forward` | [`submodules.py:717-756`](../mstar/model/pi05/submodules.py#L717-L756) | one `_euler_step`; **always** returns both loop-back edges |
| `_euler_step` | [`submodules.py:757-809`](../mstar/model/pi05/submodules.py#L757-L809) | `t = 1 - idx/num_steps` → sincos embed → `time_mlp` → `adarms_cond` → `action_in_proj` → action expert (frozen prefix KV) → `action_out_proj` = velocity → `x + dt·v`, `dt = -1/num_steps` |

Implementation points worth preserving:

- **Prefix KV frozen.** `write_store=False` for all 10 iterations — the prefix
  is written once during `prefill` and read-only thereafter. Correct encoding
  of Pi0.5 semantics, and it means the action suffix never grows the cache.
- **K/V dims aligned to PaliGemma.** The action expert's `num_kv_heads` /
  `head_dim` match the prefix expert
  ([`components/action_expert.py:52-75`](../mstar/model/pi05/components/action_expert.py#L52-L75))
  so it can attend to the same paged KV cache, while Q-side work happens in
  `action_hidden_size` (1024 for gemma_300m).
- **adaRMS conditioning.** `AdaRMSNorm(h, cond_dim=h)` twice per layer plus a
  final norm; `adarms_cond` comes from `Pi05TimeMLP` over the sincos embedding.
- **Numerical parity patches.** The sincos `fraction` is computed in float64
  (bf16's ~3 digits round the high-frequency components, and the error
  compounds through `time_mlp` → adaRMS → 18 layers); norm params are forced
  back to fp32 after `.to()`
  ([`submodules.py:334-346`](../mstar/model/pi05/submodules.py#L334-L346)),
  matching lerobot's `to_bfloat16_for_selected_params`.
- **Reused time-embedding buffer.** Pre-allocated at the largest capture batch
  size and written in place (`output_buffer[:, :K] = sin(...)`) rather than
  `cat` — required for stable addresses under CUDA-graph capture.

## 3. Loop termination and output handoff

`_forward_action_gen` returns both self-edges on *every* iteration, including
the last. The handoff is done by the `Loop` primitive
([`graph/base.py:519-552`](../mstar/graph/base.py#L519-L552)):

1. `maybe_cache_output` snapshots `tensor_info` for any edge whose name is in
   `_output_names` into `_cached_outputs`.
2. Non-final iteration → `_advance_one_iter()` → `_uncache_outputs()` clears the
   cache, so only the **last** iteration's value survives.
3. Final iteration (`curr_iter+1 == max_iters`) → fill `outputs` from the cache,
   and return `_loop_back_inputs` as `filtered_signals` so the caller does **not**
   route the two self-edges.

Consequence: the terminal output edge **must** be named `noisy_actions` to match
the section's loop-back edge. The name is a graph-internal key; the
client-facing bucket is set by `output_modality="action"`. BAGEL's `image_gen`
uses the identical convention with `latents`.

## 4. CUDA-graph capture granularity

[`submodules.py:407-455`](../mstar/model/pi05/submodules.py#L407-L455):

- `action_gen` → `BasicBatchedCudaGraphConfig`, `input_seq_len=action_horizon`,
  capture batch sizes `[1,2,4]`, `compile=True`
- `prefill` → `FlashInferPackedCudaGraphConfig`, token buckets `[512,1024,1800]`

**The capture is one Euler step, not the loop.** 10 steps = 10 replays.

`action_horizon` and `action_dim` are baked into the captures, which is why the
DROID variant sets `action_horizon: 15` via `model_kwargs` in
[`configs/pi05_droid.yaml`](../configs/pi05_droid.yaml) at server-init time
rather than per request.

## 5. openpi, for contrast

[`openpi/src/openpi/models/pi0.py:217-279`](../../openpi/src/openpi/models/pi0.py#L217-L279):
one prefix forward to fill `kv_cache`, then

```python
x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
```

with `cond: time >= -dt/2` (float-error robust) and `kv_cache` captured as a
closure constant. The whole `sample_actions` is wrapped by
`nnx_utils.module_jit` ([`policies/policy.py:64`](../../openpi/src/openpi/policies/policy.py#L64)).

| Dimension | mstar | openpi (JAX) |
|---|---|---|
| Loop carrier | `Loop` primitive, worker-scheduled | `jax.lax.while_loop`, inside XLA |
| Host round trips | **1 per step** (10/request) | **0** inside the loop |
| Termination | `max_iters` counter (`_finish_signal` supported but unused) | `time >= -dt/2` |
| Compilation unit | 1 step = 1 CUDA graph replay, wrapped in `torch.compile` | prefill + entire loop = 1 JIT'd HLO |
| Attention | FlashInfer **paged** KV, `write_store=False` | dense `kv_cache` + explicit concatenated `full_attn_mask` |
| Initial noise | worker-side `manual_seed(md5(request_id)[:4])`, server-reproducible | caller-supplied `rng` key |
| Batching | cross-request continuous batching (`can_batch=True`; the `Loop` guarantees every request in a batch is at the same iteration) | fixed batch shape, recompiles per shape |
| Multi-request / multi-model | native, shares the runtime with every other model | single model, in-process |
| State tokens | decimal string appended to the prompt, one `text_inputs` stream | handled explicitly in `embed_suffix` |

## 6. Where the cost lands

From [`perf_pi05_droid.md`](../test/pi05/perf_pi05_droid.md) (H200, DROID,
`action_horizon=15`, `num_flow_steps=10`):

| Node | Walk | execs/req | fwd/exec | total |
|---|---|---:|---:|---:|
| `vit_encoder` | prefill | 1 | 6.28 ms | 6.28 ms |
| `LLM` | prefill | 1 | 7.77 ms | 7.77 ms |
| **`LLM`** | **action_gen** | **10** | **3.71 ms** | **52.48 ms** |

`action_gen` is **79 %** of model compute (52.48 of 65.87 ms).

Each replay also pays two hardcoded blocking syncs — `completion_event.synchronize()`
at [`worker.py:1688-1698`](../mstar/worker/worker.py#L1688-L1698) and
`_prematerialize_for_check_stop` → `side.synchronize()` at
[`worker.py:1715`](../mstar/worker/worker.py#L1715) / `:1939`. Both are gated on
`torch.cuda.is_available()`, not on `enable_prof`, so **Pi0.5 pays 10 blocking
CPU↔GPU round trips per request** regardless of configuration.

Corroborating evidence: the documented "first run after launch is 19 ms faster"
anomaly lands **entirely** on `action_gen` (2.47 → 3.71 ms/step, +50 %) while
both prefill nodes move by 2 %. That is exactly the signature of a stage
dominated by many small sequential kernels across repeated launches.

## 7. Optimization targets

1. **Sink the loop into a single forward.** Make `action_gen` a plain
   `GraphNode` that runs all `num_flow_steps` iterations internally, and
   capture the whole thing in one CUDA graph. This removes 9 replays' worth of
   preprocess / postprocess / sync per request. Cost: per-step scheduling
   granularity, which Pi0.5 does not use. This is the primary target.
   - Cross-request batching survives (`can_batch` is already `True` and every
     request in a batch is at the same iteration anyway).
   - Capture cost grows: `action_horizon`, `action_dim`, *and* `num_flow_steps`
     all become baked-in.
2. **Make the two syncs skippable** when the node's output does not feed a stop
   decision. The perf doc already establishes that the sampling sync is dead
   code for pi05.

## Known stale documentation (found while reading)

- [`pi05_model.py:421`](../mstar/model/pi05/pi05_model.py#L421) and
  [`test/modular/test_pi05_model.py:92`](../test/modular/test_pi05_model.py#L92)
  both reference `Loop._replace_outputs_for_final_iter`. **That method no longer
  exists** in `graph/base.py`. The semantics they describe (match by name, hand
  off on the final iteration) are still correct, but the mechanism is
  cache-per-iteration + emit-at-end, not an in-place swap.
- The `logger.info` in
  [`get_cuda_graph_configs`](../mstar/model/pi05/submodules.py#L407-L455)
  states that `num_flow_steps` denoising iterations run *inside* the captured
  graph. They do not — the capture is a single Euler step. The intended claim is
  that the denoising step count is independent of `action_horizon`.
