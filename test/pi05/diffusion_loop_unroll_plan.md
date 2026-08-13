# Pi0.5 diffusion loop: unroll the 10 Euler steps into one CUDA graph

## Context

Pi0.5 的去噪循环目前放在 graph scheduler 层的 `Loop` 原语里
（[pi05_model.py:430-448](mstar/model/pi05/pi05_model.py#L430-L448)，`max_iters=num_flow_steps=10`）。
后果是每一步 Euler 都是一次独立的 node execution：一次 CPU 调度 → 一次
`graph.replay()` → 回到 CPU。CUDA graph 确实抓到了，但粒度是**单步**
（capture 日志里 `num_tokens=15`＝`action_horizon`，不是 150）。

实测（用户提供的真实 server log，`MSTAR_PHASE_TIMING`）：

```
await_gpu:   p50=0.20ms  p95=3.38ms  mean=0.97ms  n=268
iter_total:  p50=2.24ms  p95=6.53ms  mean=2.83ms  n=200
speculate:   p50=0.05ms  p95=0.07ms  mean=0.05ms  n=268
submit_spec: p50=1.46ms  p95=2.75ms  mean=1.62ms  n=200
```

`await_gpu` p50≈0 → 按 [worker.py:2073-2075](mstar/worker/worker.py#L2073-L2075)
自己的注释就是「GPU 已完成、在空转」，瓶颈在 CPU。`submit_spec` 1.46ms 占
`iter_total` 65%，主要是 [worker.py:2325](mstar/worker/worker.py#L2325) 的
`spec_launch_started_event.wait(timeout=0.005)` 跨线程握手。
每请求 12 次 node execution（1 ViT + 1 prefill + 10 action_gen），
10 步去噪约 22ms 里只有 ~2ms 是 GPU 计算 → **约 20ms 纯气泡，占 ~65ms JCT 的 30%**。

已排除：fairness yield、pre-plan 超时、graph miss 回落 eager。省下来的是
**框架调度开销**，不是 kernel launch 开销（后者只有几十 µs）。

目标：把 10 步循环搬进 node 内部，一次 capture 覆盖完整循环，
JCT ~65ms → ~45ms。先例是
[qwen3_omni/submodules.py:1538-1560](mstar/model/qwen3_omni/submodules.py#L1538-L1560)
的 `forward_depth_unrolled`，和
[cosmos3/submodules.py:1413-1425](mstar/model/cosmos3/submodules.py#L1413-L1425)
的 `capture_forward_method="forward_captured"` + `advance_seq_lens=False`。

## 关键前提（已在 runner 代码中确认）

- `capture_forward_method` 由 [cuda_graph_runner.py:581-673](mstar/engine/cuda_graph_runner.py#L581-L673)
  的 `getattr(submodule, config.capture_forward_method)` 取出，默认 `"forward_batched"`。
- `submodule.preprocess()` 在 graph **外**执行
  （[cuda_graph_runner.py:765-845](mstar/engine/cuda_graph_runner.py#L765-L845)），
  其返回的 tensor 被 `_intern_static_buffer` 固化为静态 buffer。
  所以 attention plan 只做一次、10 步共用 —— 这正是我们要的（prefix 冻结、
  `write_store=False`）。
- 捕获方法的返回值 `{rid: {name: [tensor]}}` 直接进 `_build_slot_from_capture`
  → `static_outputs`（[cuda_graph_runner.py:1499-1545](mstar/engine/cuda_graph_runner.py#L1499-L1545)），
  只要保持和现有 `_forward_action_gen_batched`
  （[submodules.py:669-700](mstar/model/pi05/submodules.py#L669-L700)）一样的结构，
  **runner 不需要任何改动**。

## 实施步骤

### 1. 新增 `_forward_action_gen_unrolled`（`mstar/model/pi05/submodules.py`）

放在 `_forward_action_gen_batched` 旁边。签名与之一致（同样从
`preprocess` 的输出接 `noisy_actions` / `fraction` / `time_emb_buffer` /
`seq_lens` / `cache_handle` / request_ids）。差别只有两点：

- 忽略传入的 `timestep_index`，内部自建 `ts = torch.zeros(bs, dtype=long)`
  （或直接用 Python-static 的 `i` 构造 tensor，见下）。
- 主体是 `for i in range(self.config.num_flow_steps): noisy, ts = self._euler_step(...)`，
  纯 Python 循环，capture 时完全展开。

复用现成的 [`_euler_step`](mstar/model/pi05/submodules.py#L757-L812) 不改语义
（它已经处理 per-request `[N]` 的 timestep）。

**坑 1 — `time_emb_buffer` 原地复用。**
[`sincos_timestep_embedding`](mstar/model/pi05/components/flow_matching.py#L37-L41)
把结果原地写进 `output_buffer`。单步 capture 时没问题，10 步展开后 10 次写同一块
内存：第 i 步的 `time_mlp(time_emb)` 必须在第 i+1 步覆写之前消费完。
CUDA graph 里 kernel 是严格顺序的，`time_mlp` 的读发生在下一步的写之前，
**在图内是安全的**；但为了不依赖这个隐式顺序、也便于 eager 下调试，
建议把 `_get_time_emb_buffer` 扩成 `(num_flow_steps, max_bs, hidden)`，
第 i 步取 `buffer[i, :bs]`。改动局限在
[submodules.py:387-402](mstar/model/pi05/submodules.py#L387-L402)。

**坑 2 — timestep tensor 必须在图内演进。**
`next_index = timestep_index + 1` 产生的是图内 tensor，跨步传递没问题，
不要在循环里做 `.item()` / `.cpu()` / Python 分支。`t = 1.0 - idx/num_steps`
已经是纯 tensor 运算，保持原样。

### 2. 改 CUDA graph config（`submodules.py:407-455`）

在已有的 `BasicBatchedCudaGraphConfig(capture_graph_walk="action_gen", ...)` 上加：

```python
capture_forward_method="_forward_action_gen_unrolled",
advance_seq_lens=False,
```

`advance_seq_lens=False` 是**必须**的：prefix 冻结、每步重读同一批 page，
若让它推进 seq_len 会跨步撑长 prefix 并污染 attention
（[cuda_graph_runner.py:1478-1485](mstar/engine/cuda_graph_runner.py#L1478-L1485) 的注释即是此意）。

同时修掉 [submodules.py:416-423](mstar/model/pi05/submodules.py#L416-L423)
那条 INFO 日志——它现在声称「10 步都在图内」，改完之后才终于变成真话。

### 3. 改 graph 拓扑（`mstar/model/pi05/pi05_model.py:430-448`）

第一步（低风险、可回退）：`max_iters` 从 `self.config.num_flow_steps` 改为 `1`，
其余保持不变。此时 Loop 只跑一轮，节点内部完成全部 10 步。

确认稳定后再做后续清理：把 `Loop` 换成普通 `GraphNode`，去掉两条回边
（`noisy_actions` / `timestep_index` 的 loop-back `GraphEdge`），
`noisy_actions` 直接 emit 到 `EMIT_TO_CLIENT`。

### 4. 清理输入路径

[`_prepare_inputs_action_gen`](mstar/model/pi05/submodules.py#L506-L530)
的 else 分支（从 `inputs["noisy_actions"]` 取上一轮结果）在 `max_iters=1` 后
成为死路径。第一步先保留（回退方便），拓扑清理时一起删掉。

### 5. 顺带修掉错误注释

[submodules.py:358-360](mstar/model/pi05/submodules.py#L358-L360) 的 `can_batch`
docstring 声称「Loop 原语保证同批请求处于同一 Euler 迭代」——不成立，
Loop 是 per-request deepcopy 的（[node_manager_utils.py:99](mstar/graph/node_manager_utils.py#L99)）。
代码本身没问题（`_euler_step` 吃 per-request `[N]` timestep），只是理由写错了。

### 6. 配置文档

`num_flow_steps` 从此被烘进 capture，变成 server-init-only。
在 [configs/pi05_droid.yaml](configs/pi05_droid.yaml) 已有的
"MUST be set at server-init time" 注释块里补上 `num_flow_steps`。

## 代价

- capture 时间与显存约 ×10（bs ∈ {1,2,4}，共 3 张图）。若 capture 过慢，
  先把 `ACTION_GEN_CAPTURE_BATCH_SIZES`
  （[submodules.py:284-289](mstar/model/pi05/submodules.py#L284-L289)）收成 `[1]` 验证。
- 失去按请求提前终止去噪 / 动态调 step 数的能力（目前没人用）。
- capture 失败是静默的（[cuda_graph_runner.py:249-290](mstar/engine/cuda_graph_runner.py#L249-L290)
  只 log warning 就回落 eager）——验证时必须显式确认日志里有 action_gen 的 capture 行。

## 验证

1. 数值等价 —— **注意：现成的两个 pi05 测试都已失效，不能直接当基线**
   （2026-08-13 在改动前的树上实测）：
   - `pytest test/modular/test_pi05_reference_equivalence.py` → 6 failed / 6 passed。
     失败全是 API 漂移的历史欠账，与本次改动无关：`sincos_timestep_embedding`
     的新签名（多了 `fraction` / `output_buffer`）没同步到测试，
     `Pi05ViTEncoderSubmodule._preprocess_one` 已改名为 `_prepare_one`。
   - `pytest test/modular/test_pi05_model.py` → 3 failed / 14 passed（同类漂移，
     外加 `get_kv_cache_config()` 现在返回 list 而非单对象）。
   - `python test/pi05/probe_mstar_vs_lerobot.py` → 直接
     `ModuleNotFoundError: No module named 'lerobot'`，当前环境跑不了；
     `compare_with_lerobot.py` 同理。

   因此实际的等价性验证走**端到端自比对**：改动前先用
   `python test/pi05/action_request.py`（固定 seed、固定输入）录一份 baseline
   动作轨迹，改动后重跑并逐元素 diff。展开 capture 不改变数学（复用同一个
   `_euler_step`），预期是 bitwise 或接近 bitwise 一致。

   顺手（可选，不阻塞）：修掉上面 9 个漂移的断言，让这两个文件重新可用。
2. capture 日志：启动后确认 `Captured CUDA graph for ... action_gen` 出现，
   且 `num_tokens` 仍为 15（每步 token 数不变，变的是图内步数），
   没有 "Failed to capture" warning。
3. 性能（`MSTAR_PHASE_TIMING=200`）：
   ```bash
   mstar serve pi05 --gpus 0 --port 8000 --cache-dir /home/cong/pi05 \
     --config /home/cong/repo/mstar/configs/pi05_droid.yaml --log-level INFO

   BENCH="PATH=/home/cong/miniforge3/envs/mstar/bin:$PATH PYTHONPATH=/home/cong/repo/mstar"
   env $BENCH python benchmark/runner.py --url http://localhost:8000 \
     --model pi05 --dataset droid --request-type vision_language_action \
     --num-requests 30 --num-warmup 10 --max-concurrency 1 \
     --profiling-type closed_loop \
     --droid-hf-cache /home/cong/.cache/huggingface \
     --local-cache ./mstar-benchmark-cache/ --output-dir "$OUT/bench_unrolled"
   ```
   预期：action_gen 的 `iter_total` 样本数从每请求 10 降到 1；
   `await_gpu` p50 从 0.20ms 明显上升（GPU 重新成为瓶颈）；
   JCT ~65ms → ~45ms。
4. 回归：并发 `--max-concurrency 4` 跑一轮，确认 batched 路径
   （bs=2/4 的图）动作输出与 bs=1 一致。
