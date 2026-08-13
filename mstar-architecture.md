# M* (mstar) — 架构梳理

> 基于 `/home/cong/.openclaw/workspace/mstar` 当前 main 分支(commit `95f793c0`)
> 源码阅读结果;核心文件路径均标注,方便回头翻。

---

## 1. 一句话定位

**M\*** 是一个**多模态推理 serving 系统**,核心抽象叫 **Walk Graph**:模型被表达成一张由"组件节点"组成的数据流图;每个请求是图上的一次 **Walk**;**一个 Conductor + N 个 Worker** 的 runtime 同时服务所有模态(text / image / audio / video / action)、所有模型家族(unified / omni / speech LM / VLA / world model),并对每类组件匹配各自的 fast path。

> "LLM serving stacks assume inference is a single autoregressive loop. Composite models broke that assumption." — README

---

## 2. 顶层形态

```
            ┌──────────────────────────────────────────────────────────┐
client ──▶  │  API Server process (FastAPI, uvicorn)                   │
(HTTP /     │   ├─ /v1/chat/completions  /v1/images/generations         │
 SDK /      │   ├─ /v1/audio/speech       /v1/videos/generations         │
 OpenAI)    │   └─ native /generate                                     │
            │       │                                                   │
            │       │  ZMQ (Rust or pyzmq, IPC sockets)                 │
            │       ▼                                                   │
            │  Conductor process  (单实例)                              │
            │   ├─ 编排请求 → Walk                                      │
            │   ├─ 分配 WorkerGraphs → Worker 实例                      │
            │   ├─ 维护 request state(partition state, persist signals,  │
            │   │  streaming connections, profiling)                    │
            │   └─ 主循环轮询 ZMQ 消息,fan-out 输入 / fan-in 完成信号    │
            │       │                                                   │
            │       │  ZMQ (control mesh)                               │
            │       ▼                                                   │
            │  Worker process × N(每 GPU 一个)                          │
            │   ├─ WorkerGraphQueues:按 (node, walk, rid) 维护就绪队列   │
            │   ├─ MicroScheduler:连续批 / 投机调度                      │
            │   ├─ EngineManager:按节点 EngineType 调 fast path          │
            │   └─ TensorManager:跨 worker / 跨 partition 流转 tensor    │
            │       │                                                   │
            │       │  tensor transport(SHM / TCP / RDMA / Mooncake /    │
            │       │  Rust SHM arena)                                  │
            │       ▼                                                   │
            │  PyTorch / FlashInfer / CUDA / NCCL                       │
            └──────────────────────────────────────────────────────────┘
```

**重要边界:**
- API Server 进程、Conductor 进程、每个 Worker 进程都是**独立的 OS 进程**(spawn 上下文),通信全靠 ZMQ IPC socket + 进程间 tensor transport
- 模型加载 / CUDA Graph 捕获 / TP-SP 集合初始化都在 Worker 端完成;Conductor 完全不知道 PyTorch

---

## 3. 模块地图(主包 `mstar/mstar/`)

| 模块 | 行数级 | 职责 |
|---|---|---|
| `api_server/` | ~1700 | HTTP 入口、文件上传、多模态解码、OpenAI 兼容层 |
| `cli/main.py` | 202 | `mstar serve <model>` 一键命令 |
| `client/` | ~400 | Python SDK(`MStarClient`) |
| `conductor/` | ~1000 | 调度核心 — **本节重点** |
| `worker/` | ~3800 | 每个 GPU 一个 Worker — **本节重点** |
| `graph/` | ~1500 | Walk Graph 原语 — **本节重点** |
| `model/` | — | 各模型声明 + 组件实现 |
| `engine/` | — | fast path(paged attn / KV cache / CUDA graph / stateless) |
| `streaming/` | — | chunk 策略、流式 buffer、partition topology |
| `distributed/` | — | TP × SP mesh、`ShardingConfig`、`GlobalParallelConfig` |
| `communication/` | — | tensor transport + ZMQ control mesh |
| `utils/`, `profile/` | — | 日志 / profiling / IPC 序列化 |

---

## 4. 核心抽象一:**Walk Graph**(`mstar/graph/`)

四个**组合原语** + 三个**状态 dataclass**,模型就被表达成它们的一棵树。

### 4.1 原语(`graph/base.py`)

| 原语 | 干什么 |
|---|---|
| `GraphNode` | 叶子 — 一个可执行节点(LLM / encoder / decoder / 视觉塔 / flow head …) |
| `Sequential(*sections)` | 顺序组合 |
| `Parallel(*sections)` | 并行组合(共享输入,产出汇合,内部连接在 `get_inputs_outputs` 中被识别并消解) |
| `Loop(section, max_iters, outputs, accumulated_outputs)` | 循环;`outputs` 在循环结束时一次性 emit,`accumulated_outputs` 跨 iter 累加 |

例:`OrpheusModel.get_graph_walk_graphs()`(`model/orpheus/orpheus_model.py:108-160`)就把模型表达成:

```python
prefill    = GraphNode("LLM", inputs=[text_inputs],
                       outputs=[...→ persist "new_token",
                                StreamingGraphEdge → snac_decoder])
decode     = Loop(section=GraphNode("LLM", inputs=[text_inputs],
                                    outputs=[loop-back text_inputs→LLM,
                                             StreamingGraphEdge → snac_decoder]),
                  max_iters=max_output_tokens)
snac_chunk = GraphNode("snac_decoder", inputs=[new_token],
                       outputs=[→ EMIT_TO_CLIENT "audio_chunk"])
```

→ 三个 walk,跨两个 partition(LLM / SNAC),通过 `StreamingGraphEdge` 异步连起来。

### 4.2 数据结构(`graph/base.py`)

- **`GraphEdge`** — 有向边:`next_node`、tensor 描述(`TensorPointerInfo` 列表),以及一系列 flag:
  - `persist` — 跨 forward pass 保留(由 conductor 持有 ref)
  - `conductor_new_token` — 算入 output token 计数
  - `is_streaming` — 流式边(token 在目的 buffer 累积)
  - `output_modality` — `text/image/video/audio`,供客户端 emit
  - `_persist_for_loop` / `_final_stream_chunk` — 循环复用语义
  - TP 分片元数据(`_total_fanin` / `_shard_dim`)
- **`TensorPointerInfo`** — 跨进程的 tensor 描述符:shape / dtype / nbytes / uuid / source_session / source_entity / source_tp_rank;**不携带真实数据**,数据通过 transport 按需拉取
- **`NodeInputsOutputs`** — 一个 section 对外的 `ext_inputs` / `ext_outputs` / `loop_back`,由 `Sequential` / `Parallel` / `Loop` 在构造时静态推导
- **`ReadySignals`** — 单个节点当 iter 的就绪状态;每个 `GraphNode` 持有两份(`ready_signals` / `ready_next_iter`)以吸收 loop-back 输入;`clear()` 时通过 `_tensor_manager.dereference` 释放 tensor 引用

### 4.3 状态机(`graph/base.py`)

三套 `GraphStateRegistry`:

- `GraphStateRegistry` — 顶层,管理一组 `managed_entities`
- `LoopStateRegistry` — 嵌在 `Loop` 内,每次所有 entity 完成时调 `loop.complete_iter()` 推进 iter / 终止
- `WorkerGraphStateRegistry` — Worker 端用的:多了 `ready_names` / `ready_for_streaming` / `ready_next_iter`,并抑制 `_speculatively_scheduled` 节点的双重入队

并发正确性的关键在 `ReadySignals.update` 和 `register_ingested_input` 之间的双边记账 + tensor 引用计数(`_tensor_manager.dereference` 只在当前 iter 的 ready_inputs 上调用,persist / loop-pinned 的不释放)。

---

## 5. 核心抽象二:**Model**(`mstar/model/base.py`)

每个模型一个 Python 文件,继承 `Model` ABC,只声明**图的形状**和**状态转移**,不写执行逻辑。核心方法:

| 方法 | 作用 |
|---|---|
| `get_graph_walk_graphs() → dict[str, GraphSection]` | 声明每个 walk 的图 |
| `get_node_engine_types() → dict[str, EngineType]` | 节点 → engine(KV_CACHE / STATELESS / DIFFUSION / AUDIO_CODEC / …) |
| `get_kv_cache_config() → list[KVCacheConfig]` | AR 节点的 KV cache 配置 |
| `get_sampling_config(node, kwargs) → SamplingConfig` | 采样参数 |
| `get_initial_forward_pass_args(partition, input_modalities, output_modalities, input_signals, model_kwargs)` | 把请求的初始输入映射成 `ForwardPassArgs`(对应 walk 的 `inputs` + `full_metadata`) |
| `get_partition_forward_pass_args(partition, metadata, persist_signals, incoming_connections)` | **状态机转移函数**:每次 partition 完成一次 forward pass,告诉 conductor 下一步走哪个 walk、塞什么 inputs、要不要 `request_done` |
| `get_partition_topology() → PartitionTopology` | 异步 partition + `StreamingConnection` |
| `get_partitions() → list[PartitionDefinition]` | partition 定义 |
| `get_submodule(node, device, tp_group, sp_group, autocast_dtype) → nn.Module` | 节点的 nn.Module,可选带 TP/SP group |
| `process_prompt(prompt, modalities, tensors, **kwargs) → NameToTensorList` | 预处理(tokenize + 模态特化派生张量,如 Qwen3-Omni 的 `pixel_values`) |
| `postprocess(output, modality, request_kwargs) → bytes` | 把输出张量编码成 utf-8 / png / wav 等字节流 |
| `load_image / load_audio / load_video(filepath, device)` | 默认实现(torchvision / torchcodec) |

注册表(`model/registry.py`):`bagel / cosmos3 / cosmos3_droid / cosmos3_super / orpheus / qwen3_omni / qwen3_tts / pi05 / vjepa2 / vjepa2_ac / whisper_large / higgs_audio` 一一对应 `HF_MODELS[model_name]['model_path_hf']`。

### 5.1 `WorkerGraph` — 模型的物理分解

模型图是**逻辑**的;YAML `node_groups` 把它切成 `WorkerGraph`,每个 WG 是一组映射到同一组 GPU 上的节点,带 TP × SP mesh。

`_divide_into_worker_graphs`(`model/base.py`)做了三件事:

1. **递归切**:每个 `GraphNode` 单独成一个 WG;`Sequential` 中**同 group** 的相邻 section 会被合并;`Parallel` 中**同 group** 且非 streaming-consumer 的子 section 会被合并
2. **TP × SP mesh**:`tp_size` / `sp_size` 在 `__post_init__` 里把一维 `ranks` 摊成 `[_tp_ranks]`、`[_sp_ranks]`、`[_instance_ranks]`(一个 instance = `tp*sp` 个 rank,作为 conductor 的 lockstep 路由单元)
3. **Loop 重建**:每个 per-worker loop 实例只保留它能产出的 `outputs` / `accumulated_outputs`,且外部输入会被显式标注 `_external_inputs` 用于 re-inject

---

## 6. 核心抽象三:**Conductor**(`mstar/conductor/conductor.py`)

**Conductor 是一个进程**,做四件事:

1. **读 YAML 配置 → 派生 `WorkerGraph` 列表、`ShardingConfig`(带 TP/SP groups)**
2. **为每 rank spawn 一个 Worker 子进程**(`_launch_workers`),SIGTERM 改成 `SystemExit` 让 atexit 跑 transport cleanup(注释讲过 SHM segment 泄漏的历史)
3. **`communicator = ZMQ PUSH/PULL`,和所有 worker、api_server、preprocess_worker 直连**(没有 broker)
4. **主循环**(`run`):轮询 ZMQ 消息 → 调 `_process_*` → 推进请求状态

### 6.1 请求生命周期

```
API Server ─NewRequest─▶ Conductor._ingest_request
                              │
                              ├─ 超并发? → waiting_queue
                              └─ _do_ingest_request:
                                    ├─ _assign_worker_graphs_to_workers
                                    │     (per-group_id DP pick, lockstep instance)
                                    ├─ 建 partition_states / partition_definitions /
                                    │   streaming_connections / sampling_configs /
                                    │   ShardingConfig
                                    ├─ _update_persist_ref_counts(初始 inputs)
                                    └─ for 每个 partition:
                                          fwd_args = model.get_initial_forward_pass_args(...)
                                          for 每个 worker:
                                            _split_inputs_to_workers(sharding_config, fwd_args.inputs)
                                            send(worker, NewRequest(...))

Worker ─WorkerGraphsDone─▶ Conductor._process_worker_graphs_done
                              ├─ merge persist_signals(by uuid + tp_rank)
                              ├─ 累加 per-label-seq-info / token counts(streaming)
                              ├─ 标记 wg 各 TP rank 完成
                              └─ 若整个 partition 当前 walk 完 → done_partitions.append

Conductor 主循环:对 done_partitions:
  _process_done_forward(rid, partition)
    ├─ model.get_partition_forward_pass_args(...)
    │     ← 状态机转移:返回 (next_walk, inputs, request_done)
    ├─ 命中 max_output_tokens → request_done=True
    ├─ request_done → mark pstate.is_done + producer_done signals
    ├─ 有 inputs   → _send_partition_inputs(...)
    └─ 无 inputs    → partition 自触发(StreamBuffer 自己 ping)

全 partition is_done → _process_request_done → 发 api_server "request_complete"
```

### 6.2 几个关键不变量

- **请求种子**:`seed = md5(request_id)[:4]`,跨进程稳定(为的是 server-side sampler noise 复现)
- **TP lockstep**:一个 worker graph 只能属于一个 sharding group;整个 `tp*sp` instance 一起路由,否则 SP all-to-all 会脱锁
- **persist tensors** 用引用计数(`persist_signal_ref_cnt`),`_un_persist_tensors` 只 un-persist 不再被引用的 uuid
- **TP all-reduce 扇出**:`_split_inputs_to_workers` 按 `(source_tp_rank, _source_node_name, _source_graph_walk)` 分组,再调 `sharding_config.fanout_graph_edges`,消费端 fan-in 拼回
- **吞吐上限**:`max_concurrent_requests`(可配,超出进 `waiting_queue`)
- **优雅退出**:`SIGTERM → SystemExit → atexit → transport cleanup`,C 卡住时 escalate 到 SIGKILL,孤儿 SHM segment 由下次启动 sweep 回收

### 6.3 并发与投机

- **Loop 的 spec 调度** 跨 iter 不阻塞:`ReadySignals.ready_next_iter` 提前一 iter 吸收,worker 的 `_can_speculate` 据此提前组 batch
- **Streaming buffer 走 `StreamingConnectionState`**:每个 partition 自己 `producer_done` / `consumed_count`,conductor 不必串行驱动 consumer(Orpheus / Qwen3-Omni / Higgs-Audio 这类 LLM+audio codec 模型的核心加速来源)

---

## 7. Worker(`mstar/worker/worker.py`,~2447 行)

**一个 Worker = 一个 GPU = 一个进程**。组件:

| 子模块 | 干啥 |
|---|---|
| `WorkerGraphsManager`(`node_manager_utils.py`,748 行) | 维护每 (worker_graph, walk) 一份 `WorkerGraphQueues`;跟踪 ready / ready_next_iter / streaming 队列 |
| `MicroScheduler`(`micro_scheduler.py`,367 行) | 连续批 + 投机(spec)调度;产出 `ScheduledBatch` |
| `EngineManager`(`engine_manager.py`,237 行) | 按 `EngineType` 调 fast path:`KV_CACHE_ENGINE` → paged attn、`STATELESS_ENGINE` → CUDA Graph、`DIFFUSION` → CFG 并行 |
| `TensorManager`(`communication/tensors.py`) | 跨 worker / 跨 partition 的 tensor 引用、传输、生命周期 |
| `StreamBuffer`(`streaming/stream_buffer.py`) | 累积 streaming edge 来的 token,触发 chunk 调度 |
| `WorkerProfileInfo` | NVTX / 自定义 timing |

### 7.1 `Worker.run()` 大致流程(基于 worker.py 头文件 + conductor 入口)

1. `setup_done` 阶段:加载权重 → warmup → CUDA Graph capture → 给 conductor 发 `SETUP_DONE`
2. 主循环:从 ZMQ 收消息(`NEW_REQUEST` / `INPUT_SIGNALS` / `REMOVE_REQUEST` / `UNPERSIST_TENSORS` / `STOP_LOOPS` / `SCHEDULE_TP_NODE` 等)
3. 把新输入按 rid 塞进对应 worker graph 的 queue
4. `MicroScheduler` 调度 ready 的 node → 调 `EngineManager` 执行 → 把输出包装成 `GraphEdge` → 走 tensor transport 广播 / fanout
5. 一个 walk 的所有 worker_graph 跑完 → 给 conductor 发 `WorkerGraphsDone`

### 7.2 投机调度(`worker.py` 内的 `Speculation` dataclass)

- 同一个 decode 节点 iter K → iter K+1 之间,如果 loop-back 产物已经 ready,就**提前**组 batch K+1
- consumed_edges 记录了 spec batch 从 batch_N 拿的 `(name, next_node)`,`dropped` 在推理结果不对时回滚
- `_can_speculate` 是节点级开关(`GraphNode.enable_async_scheduling`),BAGEL 的 `flow-loop LLM` / `combine_cfg` 因为 CFG 分支需要 KV cache 同步快照,**关掉了 spec**

---

## 8. Engine(`mstar/engine/`)— 每组件的 fast path

`EngineType` 枚举(从代码推断)+ 对应实现:

| EngineType | 在哪 | 干啥 |
|---|---|---|
| `KV_CACHE` | `kv_cache_engine.py` + `cache_manager.py` + `cpu_page_pool.py` | AR 推理 — FlashInfer paged attention + 连续批 + PagedKV;CPU page pool 支持 offload(LRU / MOST_PAGES 淘汰策略) |
| `STATELESS` | `stateless_engine.py` + `cuda_graph_runner.py` | encoder / decode / diffusion 单次前向 → CUDA Graph 捕获 |
| (混合) | `kv_store.py` | 跨进程的 KV cache store,支持 Mooncake 传输 |

每个 model 在 `get_submodule()` 返回自己的 nn.Module;EngineManager 按 `node_name → EngineType` 决定调用哪个 engine,**对模型代码完全透明**。

---

## 9. Tensor Transport(`mstar/communication/`)

数据在 worker 之间不复制 GPU → GPU,只复制一次:**生产方写 buffer → 描述符(`TensorPointerInfo`)走 ZMQ → 消费方按需拉取**。

可选 backend(`CommProtocol` 枚举):

| Protocol | 适用场景 |
|---|---|
| `SHM` | 单节点,默认零拷贝(`/dev/shm` per-uuid 文件,最近加入 Rust `mstar-shm-arena` arena,带 orphan sweep) |
| `TCP` | 跨节点 fallback,可选 `cuda` 设备(zero-copy) |
| `RDMA` | 跨节点高速(RoCE / IB) |

ZMQ control mesh 可选 `pyzmq` 或 `MSTAR_RUST_ZMQ=AUTO` 的 Rust 扩展(`rust/` 子项目,`maturin develop` 编译),**wire 兼容**,但延迟/吞吐更优。

---

## 10. 一次完整请求的生命周期(以 Orpheus TTS 为例)

```
1. client: client.tts("Hello", voice="tara")
2. HTTP POST /v1/audio/speech → FastAPI route (api_server/openai/serving_speech.py)
3. APIServer._handle:
     ├─ PreprocessWorker 子线程(off-process)读上传/解析 → NameToTensorList
     ├─ model.process_prompt(text, ["text"], ["audio"]) → text_inputs 张量
     └─ 发 ZMQ: api_server → conductor NewRequestConductor
4. Conductor._do_ingest_request:
     ├─ _assign_worker_graphs_to_workers(LLM / SNAC 两组 worker)
     ├─ fwd_args = orpheus.get_initial_forward_pass_args("LLM", ...)
     └─ 发 ZMQ: conductor → worker_{LLM*}, worker_{SNAC*}
5. LLM worker:
     ├─ MicroScheduler 调度 LLM node (EngineType=KV_CACHE)
     ├─ prefill → 输出 (persist "new_token") + (StreamingGraphEdge→snac_decoder)
     └─ send WorkerGraphsDone
   SNAC worker:
     └─ 暂无输入 → 等待 streaming chunk
6. Conductor 收到 WorkerGraphsDone(LLM):
     ├─ orpheus.get_partition_forward_pass_args("LLM", ...) → 返回 decode walk + 无 inputs
     │     (loop 内的 LLM 自驱:loop-back text_inputs 会自喂)
     └─ 标记 pstate 为 "等下一次 LLM 完成"
7. LLM worker decode iter K:
     ├─ 输出新 token → (1) persist (2) StreamingGraphEdge → SNAC partition
     └─ SNAC worker 的 StreamBuffer 累积 token,达到 stride →
         调 snac_chunk walk → EngineType=AUDIO_CODEC(SNAC) →
         输出 audio_chunk → EMIT_TO_CLIENT
8. SNAC 走 streaming connection 的 producer_done / consumed_count 机制,
   持续 emit audio_chunk chunks 给 API Server
9. LLM 撞 max_output_tokens / EOS → orpheus.get_partition_forward_pass_args 返回 request_done=True
10. Conductor → api_server "request_complete"
11. API Server 把 chunks 拼成 WAV bytes → 返回 client
```

**关键观察:**
- LLM 和 SNAC **完全异步**:LLM 不会被 SNAC 拖,SNAC 不会被 LLM 等(sliding window 滑窗 chunk policy 控延迟)
- Conductor 在第 6 步之后基本"放养",只看 streaming token count 来推 max-tokens 决策
- 任何一步的 SHM segment / TensorPointerInfo 都是引用计数 + transport 自治清理

---

## 11. API / SDK 体系

| 层 | 文件 | 作用 |
|---|---|---|
| 原生 FastAPI | `api_server/entrypoint.py` (`/generate` 等) | 完整灵活,所有模型都有 |
| OpenAI 兼容 | `api_server/openai/{router,serving_chat,serving_images,serving_speech,serving_videos}.py` | drop-in |
| Python SDK | `client/client.py`(`MStarClient`) | `chat / generate_image / tts / generate`,带 streaming + `.to_wav()` / `.save_audio()` |
| 命令行 | `cli/main.py`(`mstar serve <model>`) | 一键启动;背后委派 `mstar-serve --config configs/<model>.yaml` |

`media_io.py` 负责上传 / 解码多模态文件;`request_types.py` 跨进程 IPC 数据类。

---

## 12. 性能设计的几个杠杆(对应 README "Fast" 段)

1. **Per-component fast path**:AR 节点走 paged attn + 连续批;encoder / decode / diffusion 走 CUDA Graph;diffusion / flow 走 CFG 并行
2. **TP × SP mesh per component**(不是 per model):可按组件组合
3. **Sliding window chunk streaming**(Orpheus / Qwen3-Omni audio):codec 不必等全部 token
4. **Component-level disaggregation + pluggable tensor transport**:SHM / TCP / RDMA / Mooncake,per-component 选
5. **Async partition**(Orpheus / Qwen3-Omni):LLM 和 codec 跨 partition 异步
6. **Persistent-cache loops**(V-JEPA 2 / 世界模型 rollouts):KV cache 跨 roll 复用

---

## 13. 扩展点 — 加一个新模型需要做什么

1. 在 `mstar/model/<your_model>/` 下建目录,继承 `Model`
2. 实现 ABC 方法:`get_graph_walk_graphs / get_node_engine_types / get_kv_cache_config / get_sampling_config / get_initial_forward_pass_args / get_partition_forward_pass_args / process_prompt / postprocess / get_submodule`
3. 把子模块(nn.Module 片段)放到 `mstar/model/<your_model>/components/` 或 `submodules.py`
4. 在 `mstar/model/registry.py` 的 `MODEL_REGISTRY` 和 `HF_MODELS` 注册
5. 在 `configs/<your_model>.yaml` 写 `node_groups`(节点 → 哪些 rank,可带 `tp_size` / `sp_size` / `graph_walks`)
6. `mstar serve <your_model>` 或 `mstar-serve --config configs/<your_model>.yaml`

(README 的 "Adding a New Model" 指南在 https://m-star.org/mstar/adding_models.html。)

---

## 14. 一些工程细节上的亮点

- **SIGTERM 改成 SystemExit**:解决历史 bug——worker 立即死亡导致 SHM segment 泄漏(`conductor.py:_worker_process_target`)
- **Per-request seed = md5(request_id)[:4]**:Python `hash()` 是 per-interpreter 盐的(`PYTHONHASHSEED`),跨进程不稳定;显式 md5 让 client 可以复现 server 端的采样噪声
- **orphan sweep** for SHM arena:优雅退出失败时,下次启动扫描 `/dev/shm/mstar-*` 清孤儿
- **TP lockstep 路由**:`WorkerGraph._instance_ranks` 是 conductor 的路由单位(整个 `tp*sp`),不是单 TP row——避免 SP all-to-all 脱锁
- **Cross-attn KVCacheConfig**:支持嵌套 dataclass 的 YAML 覆盖(`dataclasses.replace`),看 `cross_attn: {source: {field: val}}`
- **TP-only instance rank assertion**:单 group per worker graph(`v1` 简化,model 写不好就报错)

---

## 15. 当前 main 的活跃方向(从 commit log 推断)

- **Qwen3-TTS-12Hz-0.6B-CustomVoice support** — TTS 扩展
- **Pluggable routers** — 路由层抽象,迈向"many-model, agentic" 的 roadmap
- **Cosmos3 droid** — 机器人策略 serving
- **SHM tensor transport over a Rust shared-memory arena (RFC #130, Step 2)** — 用 Rust 实现 SHM arena,降低延迟
- **qwen bug fixes** — bugfix 流

整体路线图是 README 提到的 **"many-model, agentic multimodal serving"** — 在同一 graph-scheduled runtime 里把请求跨多个 model + tool 路由。

---

## 16. 值得深入读的入口(按优先级)

1. `mstar/graph/base.py` — Walk Graph 全部原语
2. `mstar/model/base.py` — Model ABC + `_divide_into_worker_graphs` + `WorkerGraph`
3. `mstar/conductor/conductor.py` — 请求生命周期(主循环在文件末尾 `run`)
4. `mstar/worker/worker.py` — Worker 主类(2447 行,慢慢看)
5. `mstar/api_server/entrypoint.py` — HTTP 入口 + FastAPI route
6. `mstar/model/orpheus/orpheus_model.py` — 最短的"完整"模型示例(LLM+SNAC 异步)
7. `mstar/model/bagel/bagel_model.py` — unified 多模态(更复杂)
8. `mstar/engine/kv_cache_engine.py` + `cache_manager.py` — paged attention engine
9. `mstar/distributed/{base,communication}.py` — TP/SP mesh + sharding fanout
10. `mstar/communication/{communicator,tensors}.py` — ZMQ control mesh + tensor transport
11. `mstar/streaming/topology.py` + `chunk_policy.py` — partition + chunk policy
12. `configs/*.yaml` — 看 node_groups 怎么写
