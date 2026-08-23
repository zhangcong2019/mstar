# pi05 prefill: overlap FlashInfer planning with the ViT replay

Status: **implemented but gated OFF** (`ENABLE_PACKED_PRE_PLAN = False`,
[kv_cache_engine.py:45](mstar/engine/kv_cache_engine.py#L45)).
Three blockers must be cleared before it can be switched on; two of them are
correctness, one is why the optimisation currently buys nothing.

## Goal

pi05's prefill node spends **~1.9 ms in `pre`**, almost all of it
`cache.plan_attention` (~1.1 ms) — CPU-side FlashInfer planning on the GPU
thread. The vit_encoder node that runs immediately before it occupies a
**~5.9 ms GPU window** during which the GPU thread is in `await_gpu` with the
GIL released. Moving prefill's plan onto the `plan_executor` thread hides it
entirely inside that window.

Target: prefill `pre` drops from ~1.9 ms to ~0.1 ms; E2E p50 71–76 ms → ~69–74 ms.

The machinery for this already exists and is used by AR decode
(`pre_plan_for_batch` + the `NUM_SLOTS=2` double buffer). It was BASIC_BATCHED
-only because `_get_basic_batched_key_for` returns `None` for anything else.
This work generalises it to `FLASH_INFER_PACKED`.

## What already landed (working tree, `cong/optimize`)

Runner side is complete and unit-tested — 15 tests in
[test/modular/test_packed_pre_plan.py](test/modular/test_packed_pre_plan.py):

- `pre_plan_for_batch` / `reset_pre_plan_state_for_slot` accept
  `num_tokens` / `seq_lens` and resolve packed keys via `_get_key_for`
  (token buckets `[512, 1024, 1800]`) instead of the BASIC_BATCHED-only lookup.
- The padding tail is planned as **zero-length** slots (`[910, 0]`, not
  `[910, 910]`), matching what `_zero_padding_input` makes the submodule's
  `preprocess` actually request on the replay path.
- `PrePlanSignature` (`seq_lens`, `is_causal`, `dtype`) is recorded per label;
  `plan_attention` verifies it before honouring the skip and falls back to an
  inline plan on mismatch, joining `_plan_done_event` onto the default stream
  first so a stale plan-stream write can't land last.
- `predict_input_seq_lens` hook on `NodeSubmodule` (default `None`) +
  a pi05 prefill implementation.
- **Independent bug fix, keep regardless:** `pre_plan_for_batch` never passed
  `is_causal`, silently inheriting `plan_attention`'s `True` default. pi05
  `action_gen` (`input_seq_len=15`) routes to FlashInfer's *prefill* wrapper,
  where causal is wrong for a bidirectional walk. It now refuses to pre-plan
  unless the config declares causality. Decode (`input_seq_len == 1`) hits the
  decode wrapper, whose `plan()` takes no causal argument, and is unaffected.
- **Missing stream join, keep regardless:** `_run_flashinfer_packed` had no
  `plan_done_event` wait before replay (the basic path had one). Without it any
  packed pre-plan is a stream race.

## Blockers

### B1 — the pre-plan allocates KV pages nothing releases (correctness, hang)

pi05's `_preprocess_prefill` calls `plan_attention(...)` without `write_store`,
so it defaults to `True`: for prefill, **planning allocates and advances store
pages**. `pre_plan_for_batch` has no `write_store` surface, and
`reset_pre_plan_state_for_slot` clears the flags without releasing what the
pre-plan allocated. Every dropped or signature-rejected pre-plan therefore
leaks pages until the pool wedges — a hang with no error, which is what was
observed.

Fix: add `write_store` to `pre_plan_for_batch`, thread it into the
`PrePlanSignature`, and make `reset_pre_plan_state_for_slot` release pages a
pre-plan allocated but no replay consumed. Needs an explicit "unplan" /
page-release path on `BatchedCacheManager`; that does not exist today and is
the bulk of the work.

### B2 — `PrePlanSignature` cannot detect a stale pre-plan (correctness)

The signature is shape-only by design, so two different requests with the same
910-token prefix produce **identical** signatures. An unconsumed pre-plan left
on a slot is therefore honoured for the *next* batch, replaying the captured
graph against another request's page tables. Before this change prefill carried
no pre-plan state at all, so this was unreachable.

Fix: put batch identity in the signature — `tuple(request_ids)` plus a
monotonic per-slot generation counter bumped on every reserve. Reject on
mismatch. Cheap; do it with B1.

### B3 — the prediction source is wrong, which is why there is no speedup yet

Two measured runs showed prefill `pre` **unchanged** at ~1.9 ms with
`cache.plan_attention` still present. Root cause, from
[`_try_speculate_next`](mstar/worker/worker.py#L1362): for *continuing*
rids the speculative batch's `per_request_input_tensors` are **placeholders**
gathered before batch_N runs; the entries tied to `consumed_edges` are only
overwritten with batch_N's real outputs *after* await, in
`_thread_outputs_to_speculative`. So at pre-plan time `img_emb` is not the ViT
output — the hook reads a placeholder shape, predicts the wrong prefix length,
and the signature check (correctly) rejects it.

Fix: predict from data that is known before the ViT runs, not from the
consumed-edge placeholder. The prefix length is
`n_images * tokens_per_image + len(text_ids)`, and both terms are known at
request-admission time. Source them from the request / `per_request_info`
rather than from `img_emb.shape[0]`.

## Plan

1. **B3 first — prove the win exists.** Re-point
   `Pi05LLMSubmodule.predict_input_seq_lens` at the image count + text length.
   Temporarily instrument `pre_plan_for_batch` (apply / no-key / refuse) and
   `plan_attention` (reject) to confirm the pre-plan actually fires and the
   signature matches. If prefill's `pre` does not drop even when it fires, stop
   — B1/B2 are not worth paying for.
2. **B2** — add `request_ids` + slot generation to `PrePlanSignature`.
3. **B1** — add the `write_store` surface and the page-release path; make
   `reset_pre_plan_state_for_slot` actually release. This is the real work.
4. Flip `ENABLE_PACKED_PRE_PLAN = True`, delete the temporary instrumentation.
5. **Deferred, unblocked by B1:** once `pre_plan_for_batch` can express
   `write_store=False`, declare `causal_attention=False` on pi05's action_gen
   `BasicBatchedCudaGraphConfig` to recover its **~1.7 ms**. Both must be
   declared together — causality alone would make the pre-plan allocate and
   advance store pages the real plan never asked for. The precondition is
   already documented at the config site.

## Verification

- `conda run -n mstar python -m pytest test/modular/test_packed_pre_plan.py -q`
  (15 tests; extend for `write_store` + identity).
- Regression: `test/modular` failure count must match the stashed baseline.
  Last measured: 44 failures with and without the diff (237 passed vs 222 —
  the delta is exactly the 15 new tests). `test_reset_pre_plan_targeted.py`
  fails on `CudaGraphData.__init__` signature drift **on baseline too** — not
  caused by this work.
- End-to-end, per [perf_pi05_droid.md](test/pi05/perf_pi05_droid.md):
  30 requests / 10 warmup, `--max-concurrency 1`, `--profiling-type closed_loop`.
  Acceptance: `cache.plan_attention` leaves prefill's `pre` column and `pre`
  drops to ~0.1 ms. Read the **last** 30 profile blocks — the file holds warmup.
- Run-to-run noise is ~20 ms, so a single run cannot resolve this. Interleave
  ≥3 on/off runs against one server and compare medians.

## Measurement environment — read before benchmarking

Cost a full session's debugging; all of it avoidable.

- **IPC endpoints are per-user, not per-port.** The default socket prefix is
  `/tmp/mstar_{username}/` ([cli/main.py:137](mstar/cli/main.py#L137)),
  with fixed names `conductor.ipc`, `worker_0.ipc`, … `--port` namespaces only
  the HTTP listener. Always pass a **unique** `--socket-path-prefix`
  (`/tmp/mstar_cong_8130/`); passing `/tmp/mstar_cong` is the default and
  isolates nothing.
- **Zombie workers silently eat requests.** Killing a server's wrapper PID
  leaves its `multiprocessing.spawn` children alive, still connected to the
  shared path. ZMQ auto-reconnect re-resolves the pathname, so stale workers
  attach to your *new* conductor and the conductor's PUSH socket round-robins
  work into them. Symptom: request logged as `submitted`, never executed, no
  error, `Deferring cleanup of tensor uuid … (awaiting TENSOR_RECEIVED ACK)`,
  client times out at exactly 300 s and retries. Nine such zombies accumulated
  in one afternoon and made a *pristine baseline* hang, which produced a
  false "the environment is broken, not my diff" conclusion.
- Launch with `setsid` and kill the process group (`kill -- -PGID`).
- Pre-flight check, must print `0`:
  `ss -xlp | grep -c "$PREFIX//conductor.ipc"`
- `conda run` buffers child stdout; use `conda run --no-capture-output` or the
  server log stays empty.
- The benchmark runner needs `PYTHONPATH=/home/cong/repo/mstar`.
- Never `pkill -f "port 8130"` — the pattern matches the invoking shell and
  kills your own command (exit 144). Resolve explicit PIDs first.
- `py-spy` is installed in the `mstar` env but `ptrace_scope` blocks it for
  non-root; it cannot dump these processes.
