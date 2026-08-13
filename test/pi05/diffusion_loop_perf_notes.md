# Pi0.5 去噪循环性能简报

调查日期 2026-08-12。测量环境：单卡，`configs/pi05_droid.yaml`（`action_horizon=15`，
`num_flow_steps=10` 用默认值），benchmark `--num-requests 30 --num-warmup 10
--max-concurrency 1 --profiling-type closed_loop`。

## 0. 结论先行

Pi0.5 的 15 步 flow-matching 去噪循环被放在**图调度器层**（`Loop` 原语），每一步
都要回 CPU 走一整轮框架调度再 replay 一次 CUDA graph。实测每步框架开销约
**2.2ms**，而单步 GPU 工作量只有 **0.2ms 量级**——去噪阶段 GPU 约 **90% 时间空闲**，
折合每请求约 **20ms 纯气泡**，占 JCT（~65ms）的 **30%**。

修法是把 10 步展开进单次 graph capture。预期 JCT 从 ~65ms 降到 ~45ms。

## 1. 现状：循环放在哪

`Loop` 是图拓扑层的循环，不在被 capture 的函数内。

- `mstar/model/pi05/pi05_model.py:430-448` —
  `action_gen = Loop(section=GraphNode("LLM"), max_iters=config.num_flow_steps)`，
  回边是 `noisy_actions` / `timestep_index` 两条 `GraphEdge(next_node="LLM")`。
- `mstar/model/pi05/submodules.py:802-812` — 节点每次执行只做**一步** Euler：
  `next_actions = noisy_actions + dt * velocity`，`next_index = timestep_index + 1`。
- 末轮由 `Loop` 按名字把 section 输出换成终端输出（`output_modality="action"`
  → EMIT_TO_CLIENT），并过滤 `timestep_index` 回边（`mstar/graph/base.py:519-551`）。

所以 **N 步去噪 = N 次独立节点执行 = N 次调度往返**。

### 对比：qwen3-omni 的做法

同一个框架里，qwen3-omni CodePredictor 的 15 层深度循环写在 `forward_batched`
**内部**（`mstar/model/qwen3_omni/submodules.py:1542-1560` 的
`for group_idx in range(1, self.num_codes)`），因此被完整展开进 graph。它外层的
AR token 循环仍然是 `Loop`（`qwen3_omni_model.py:373`）。

划分依据是**这一级循环是否需要调度介入**：AR token 循环需要（EOS 判定、
continuous batching），深度循环不需要（层数固定、原子）。

pi05 的去噪循环在语义上属于后者——步数固定、无提前停止、前缀 KV 冻结——
但被放在了 `Loop` 这一级。这是全部问题的根源。

## 2. CUDA graph 现状：已 capture，但粒度是单步

capture 与 replay 都在跑，路径完整：

- capture：`mstar/engine/cuda_graph_runner.py:249-290` `warmup_and_capture()`
  → `_capture_one_basic_batched` → `:647-649` 的 `with torch.cuda.graph(...)`。
  submodule 侧不含任何 capture API，只声明 config 并提供被调用的方法。
- replay：`mstar/engine/kv_cache_engine.py:996` 的
  `if self._can_use_cuda_graph(...)` → runner 内 `:1459` / `:1692` 的 `graph.replay()`。
- 准入两道门：`submodule.can_use_cuda_graphs()`（pi05 未 override，走
  `submodule_base.py:366` 默认实现）+ `runner.can_run()`
  （`cuda_graph_runner.py:861-895`）。bs=1、num_tokens=15 均命中。

**如何从日志确认是去噪循环的 graph**：`cuda_graph_runner.py:284-285` 打印
`CudaGraphKey` 的完整 repr：

```
Captured CUDA graph for LLM: CudaGraphKey(graph_walk='action_gen', requires_cfg=False, bs=1, num_tokens=15) bs=1
```

`graph_walk='action_gen'` 即去噪循环，`'prefill'` 是 PaliGemma 前缀；两者
`submodule_name` 都是 `LLM`，只能靠 `graph_walk` 区分。

**`num_tokens=15`（= `action_horizon × bs`）而非 150，就是"只 capture 了一步"
的硬证据。**

> `submodules.py:418` 的 INFO 日志写着 `num_flow_steps=10 denoising iters runs
> INSIDE this captured graph`。**这句是错的**，应删除或改正——它会让人误判循环
> 已被展开。

## 3. 每步回 CPU 具体做什么

一次迭代的完整 host 回路（全部是 Python，无一在 device 上）：

| 步骤 | 位置 |
|---|---|
| 收 GPU 结果、登记张量 | `worker/worker.py:1780-1790` `store_and_populate_graph_edges` |
| 标记节点完成 | `worker.py:1793` → `node_manager_utils.py:370` → `graph/base.py:698` |
| 判断是否继续循环 | `graph/base.py:519-551` `Loop.complete_iter()` |
| 推进迭代计数 | `graph/base.py:505-508` `_advance_one_iter()` |
| 路由回边 | `worker.py:1798` → `node_manager_utils.py:391-430` |
| 重置 ready 标志（双 slot） | `graph/base.py:294-302` `ingest_input` |
| 调度器重新扫描 | `worker.py:2171` → `micro_scheduler.py:208-235` |
| 重跑 plan_attention / plan_rope | `submodules.py:568-586`（10 次内容完全相同） |

循环状态是纯 Python 对象——`curr_iter: int`、`is_done: bool`、`_finish_signal: bool`
（`graph/base.py:470-472`）。CUDA graph 里没有指令能读写它们，所以循环条件的
判定**物理上不可能**留在 GPU 上。

**注意精度**：回 CPU 做的不是 kernel launch（kernel 已在 graph 内，一次 replay
全部提交），而是框架层调度。所以展开省下的是框架开销，不是 launch 开销——
后者只有几十 µs，会严重低估收益。

### 同步与流水线

存在硬 host 阻塞：`worker.py:1689-1698` 每次节点执行后
`output.completion_event.synchronize()`；`worker.py:2235` 的
`pending.future.result()`（nvtx `worker.await_gpu`）。

但主循环是两级投机流水线（`worker.py:2226-2228` 注释：*await GPU(N), submit
speculated GPU(N+1) asap, then post-process N*）：

1. GPU(N) 在跑时，`_try_speculate_next`（`worker.py:1333`）预判下一步 ready 的
   节点并建好 batch N+1。
2. `reserve_replay_slot`（`:2199-2203`）抢另一个 double-buffer slot，
   `pre_plan` 扔到 `plan_executor` 线程（`:2211-2224`）跑 FlashInfer `plan()`。
3. `await_gpu` 返回后**先提交 N+1**，**再** postprocess N。

这里的 "speculation" 是**投机调度**（提前构建下一个 batch），不是投机解码，
而且它正是为循环设计的：`worker.py:1404-1411` 显式处理
`is_new_loop_iter` / `loop.curr_iter + 1 >= loop.max_iters`。去噪循环走的就是
这条路，`enable_async_scheduling` 默认 `True`（`graph/base.py:233`），pi05 未关闭。

**所以投机调度是 pi05 每步之间唯一能填住 GPU 的机制。**

## 4. 修复方案：展开 10 步进单次 capture

框架已有全部机制，**不需要碰任何 capture API**。前置条件全部满足：形状全静态、
attention plan 每步相同、无数据依赖控制流、无采样/提前退出。

### 必改

1. 新增 `_forward_action_gen_unrolled`，内部 `for i in range(num_flow_steps)`
   调 `_euler_step`；在 `get_cuda_graph_configs`（`submodules.py:432`）用
   `capture_forward_method` 指向它（该钩子见 `cuda_graph_config.py:36-40`，
   cosmos3 的 `forward_captured` 是现成先例）。
2. **`advance_seq_lens=False`**。
3. `pi05_model.py:430` 的 `Loop` 换成普通 `GraphNode`，输出直接是
   `GraphEdge(next_node=EMIT_TO_CLIENT, name="noisy_actions",
   output_modality="action", persist=True)`。
   *或者*先保留 `Loop` 但 `max_iters=1`（首轮即末轮，终端输出替换逻辑照常
   生效）——改动更小、回退更容易，建议先这样验证。
4. `_prepare_inputs_action_gen`（`submodules.py:515-521`）那条"`noisy_actions`
   不在 inputs 里就采噪声"的分支正好是展开后唯一路径，不用改；`else` 分支
   变死代码。

### 顺手的额外收益

展开后每步的 `t` 变成 Python 常量（`t = 1.0 - i/num_steps`），可在 capture 时
烘成标量，省掉 10 次 `sincos_timestep_embedding` 的 device 计算，`ts` 这个
graph 输入也可去掉。

### 坑

- `_get_time_emb_buffer` 返回复用 buffer（`submodules.py:396-402`），10 步在
  graph 内顺序覆写同一块。顺序依赖下安全，但要确认
  `sincos_timestep_embedding` 的 `output_buffer` 写入无跨步别名问题。
- capture 显存与 capture 时长按 ~10 倍算子数增长，`compile=True` 下编译时间
  也涨；bs=1/2/4 三份都要付。
- `num_flow_steps` 从此彻底 baked 进 graph，只能 server-init 时定，与
  `action_horizon` 同理。`pi05_droid.yaml` 里那段 "MUST be set at server-init
  time, never per-request" 的注释要把 `num_flow_steps` 也加进去。

### 会失去的能力

- 混步 batching（不同请求处于不同去噪步时合批）
- 动态步数 / 提前停止（`Loop` 的 `register_finished` /
  `get_dynamic_loop_iters`）
- per-step 中间动作的流式输出

当前 `max_concurrency 1` 的场景都不需要，但若之后要上真实并发的 DROID 服务，
需先想清楚。

### 收益上限

展开只消掉 action_gen 的 9 次交接，ViT 和 prefill 各自那一次还在。按 2.2ms/次
估算，**JCT ~65ms → ~45ms**。剩下 45ms 中 `await_gpu` p95=3.38ms 那部分是真实
GPU 时间，另有相当一块在 HTTP / 图像预处理 / conductor 往返,属于下一轮工作。

## 5. 建议的动手顺序

1. 线性验证归因：`configs/pi05_droid.yaml` 临时加 `num_flow_steps: 5`
   （仅测速，输出会变差），JCT 应下降约 11ms。降幅接近线性即坐实每步 2.2ms
   的固定成本。
2. 做展开（§4），先用 `Loop(max_iters=1)` 的小改动版本。
3. 数值守门：`test/modular/test_pi05_reference_equivalence.py` 与
   `test/pi05/probe_mstar_vs_lerobot.py`。
4. 复测 `MSTAR_PHASE_TIMING=200`：预期 action_gen 的 `iter_total` 样本数从
   10/请求 降到 1/请求，`await_gpu` p50 显著上升（GPU 变成瓶颈 = 好事）。
5. 清理误导性注释：`submodules.py:418` 与 `submodules.py:358-360`。

## 6. 复现命令

```bash
# 服务端（相位仪表 + 日志留档）
MSTAR_PHASE_TIMING=200 mstar serve pi05 --gpus 0 --port 8000 \
  --cache-dir /home/cong/pi05 \
  --config /home/cong/repo/mstar/configs/pi05_droid.yaml \
  --log-level INFO 2>&1 | tee /tmp/pi05_serve.log

# 压测
BENCH="PATH=/home/cong/miniforge3/envs/mstar/bin:$PATH PYTHONPATH=/home/cong/repo/mstar"
env $BENCH python benchmark/runner.py --url http://localhost:8000 \
  --model pi05 --dataset droid --request-type vision_language_action \
  --num-requests 30 --num-warmup 10 --max-concurrency 1 \
  --profiling-type closed_loop \
  --droid-hf-cache /home/cong/.cache/huggingface \
  --local-cache ./mstar-benchmark-cache/ --output-dir "$OUT/bench_warm"

# 判读
grep "phase-timing" /tmp/pi05_serve.log
grep "Captured CUDA graph" /tmp/pi05_serve.log | grep action_gen   # 期望 3 行，num_tokens=15/30/60
grep -E "plan_executor timed out|pre-plan failed|no captured graph matches" /tmp/pi05_serve.log  # 期望为空
```

有用的开关：`MSTAR_PRE_PLAN_SPEC=0`（关 pre-plan 做基线对照）、
`MSTAR_SPEC_PEEK_FOR_FAIRNESS=0`（关公平性让路）、
`MSTAR_MAX_CONSECUTIVE_SPEC_STEPS`（默认 1024）。
