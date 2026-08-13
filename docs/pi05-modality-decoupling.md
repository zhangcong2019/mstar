# 多模态输入的解耦现状：pi0.5 能否实现「文本一次、图像 30 fps」

## 背景问题

VLA 场景下，任务指令(文本)在整个 episode 内不变，而相机以 30 fps 持续产生新图像。理想形态是：文本只处理一次，图像流以自己的频率不断刷新，两者互不阻塞。

本文记录 mstar 当前架构下这件事的可行性，以及 pi0.5 / qwen3-omni / bagel 的实际机制差异。

**结论：做不到。** 障碍分三层——engine 层的 KV 所有权模型、图调度层的单游标状态机、pi0.5 模型层的 prompt 格式与 attention 语义。三层都需要改动，其中模型层是主要阻塞项。

---

## 一、两种「解耦」要分开看

讨论里最容易混淆的地方。mstar 里有两个不同层次：

| 层次 | 现状 | 体现 |
|---|---|---|
| **encoder 解耦** | 已实现 | 视觉/音频 encoder 都是 `EngineType.STATELESS`，纯函数，可独立调度、独立 batch、可放到别的 partition |
| **KV 解耦** | 存在有问题 | 所有模态的 token 汇入同一个 `KV_CACHE` node、同一份 `state`、同一个 `label`、同一条位置轴 |

qwen3-omni 的每个request可以单个text prompt + 任意张图像，encoder 解耦是可行的，并且后续token的kv cache可以append到前序token的kv cache后边；pi0.5 的多模态输入在 KV 层被强绑定，无法解耦。

---

## 二、engine 层：KV 所有权与生命周期

### 2.1 state 按 request 隔离，没有 prefix cache

KV state 索引是 `(request_id, label)`：

```python
# mstar/engine/cache_manager.py:238-240
return self.alloc_manager.get_state(request_id, label)   # request_states[rid][label]
```

**索引是请求 ID，不是内容**——连做 hash 匹配的数据结构都不存在。请求结束时无条件释放：

```python
# mstar/engine/kv_store.py:677-685
self.page_allocator.free(state.page_indices)
del self.request_states[request_id]
```

物理页会被后续请求复用，但内容不会。req2 的 `paged_kv_indices` 里不含 req1 的任何页，**没有任何路径能让 req2 attend 到 req1 的 KV**。

vLLM/SGLang 那套 automatic prefix caching 需要四件东西：按 token 内容对 page 算 hash、全局 hash→page 表、命中页引用计数、请求结束只减引用不无条件 free。mstar 没有实现。

它按 `(layer_idx, page_idx, token_range)` 做指针拷贝(`read_batched_async`)，没有内容 hash。是「同一请求的 KV 换台机器」，不是「不同请求共享相同前缀」。

pi0.5 里那个 `dense_prefix_kv`(`cache_manager.py:1462-1470`)同理——它挂在 `state` 上(`kv_store.py:175`)，作用是在同一请求的 denoise loop 内避免反复 gather frozen prefix，请求结束就没了。

多轮对话靠客户端重发历史文本、engine 重新 prefill(`adapters.py:51-59` 的 `flatten_messages` 把所有轮拍平成一段文本)。**历史是重算的，不是复用的。**

## 三、模型层：pi0.5 特有的两个阻塞项

### 3.1 robot state 被编码进文本（优先级最高）

```python
# mstar/model/pi05/pi05_model.py:498-503
bins = discretize_state(robot_state, num_bins=self.config.state_token_bins).tolist()
state_str = " ".join(str(b) for b in bins)
full_prompt = f"Task: {cleaned}, State: {state_str};\nAction: "
```

32 维 state 离散成 256 bins 后当**十进制字符串**拼进 prompt，和任务描述一起过 PaliGemma tokenizer。到了 `text_inputs` 层已经没有「哪些 token 是任务、哪些是 state」的边界。

后果：**「文本段」不是静态的。**

- 30 fps 下 state 每帧都变，token 序列逐帧不同，连 token 数都变(`"7"` vs `"128"` 字符数不同)
- 量级上，32 个数字加分隔符约 60~100 token，通常**比任务描述本身还长**——文本部分的大头恰恰是每帧都变的那部分

这条独立于 engine 能力：即使实现了通用 APC，pi0.5 也必然 hash miss。

对比 pi0 原版的布局：

```
pi0:    prefix = [image | task text]              suffix = [state_emb | action tokens]
pi0.5:  prefix = [image | task text + state 数字]  suffix = [action tokens]
```

pi0 把连续 state 过一个 `nn.Linear(state_dim → hidden)` 得到单个 embedding，放进 suffix（action expert 侧），不进 PaliGemma prefix。prefix 的文本段只依赖 task 指令，整个 episode 不变——**这才具备静态段/动态段可分离的结构。**

### 3.2 PaliGemma 是 prefix-LM（prefix 内双向 attention）

```python
# mstar/model/pi05/submodules.py:560
# Bidirectional attention over the prefix; PaliGemma is a prefix-LM.
```

术语上不是「整个模型双向」——prefix 内部双向，suffix 对 prefix 单向。

后果：prefix 内先到的 token 会 attend 到后到的 token，所以**不能先算先到的 token、再把后到 token 的 KV append 上去**——后来者会改变前者的计算结果。这直接否掉了 VLM 部分的 KV append 能力。

pi0.5 的布局让问题加倍。prefix 是 `[img_emb | text_emb]`(`submodules.py:500`)，**图像在前**：

```python
img_emb = inputs["img_emb"][0] * self._image_embed_scale
text_ids = inputs["text_inputs"][0]
prefix_emb = torch.cat([img_emb, text_emb], dim=0)
```

所以文本 KV 依赖图像有两重原因：双向性（即使换顺序也依赖）+ 位置顺序（文本排在图像之后）。想复用文本 KV，得同时改顺序和 attention 语义——那是模型语义改动，需要重训或至少精度验证。

### 3.3 pi0.5 的多图能力（一个常见误解）

**`num_cameras=3` 不是硬限制。** 计算路径全从张量形状推导：

```python
# submodules.py:217-223
pv = pixel_values.flatten(0, 1)      # N 从输入张量来
features = self.encoder(pv.float())
flat = features.reshape(-1, features.shape[-1])
```

校验只查维度数不查大小(`submodules.py:95`)。`config.num_cameras`(`config.py:28`，注释是 "typical")在整个 repo 里只有一处真读取——CUDA graph 捕获时开静态 buffer(`submodules.py:161-171`)。5 张、7 张功能上跑得通。

真正的约束：

1. **分辨率必须一致**(`torch.stack` + 全局 `vit_image_size=224`)——这条比数量限制硬，qwen3-omni 没有
2. **batch 内相机数必须一致**——不一致自动退回 sequential(`can_batch`, `submodules.py:139-145`)，不报错
3. **CUDA graph 只为 `config.num_cameras` 捕获**——不符则落 eager，功能正常性能下降
4. **训练分布**——模型在 3 相机数据上训的，换数量是 OOD。这是模型能力约束，与框架无关

---

## 四、pi0.5 vs qwen3-omni：多图处理对比

| | qwen3-omni | pi0.5 |
|---|---|---|
| N 张图的图结构 | N 个 `prefill_vision` step | 1 条 `Sequential([vit_encoder, LLM])` |
| encoder 调用 | N 次（逐张） | 1 次（相机维 flatten 进 token 维） |
| LLM prefill | N 次 forward，第 k 张 attend 前 k-1 张 | 1 次 forward |
| 每张图分辨率 | 可不同（逐张带 `image_grid_thw`） | 必须相同 |
| 跨请求 batch | vision prefill 禁止(`assert len(inputs) == 1`) | 支持(`forward_batched`) |
| 数量上限 | 无（但请求开始时定死） | 无（但受 CUDA graph 快路径与训练分布影响） |

两种设计各自匹配场景：qwen3-omni 面对用户上传的异构图片，pi0.5 面对固定标定的机器人相机组。

**共同限制：数量必须在请求开始时定死。** qwen3-omni 的 schedule 在 `get_initial_forward_pass_args` 里一次性构造，`prefill_step` 单向自增；`StreamingConnectionState` 是 partition 之间的通道，不是 client 往运行中 request 塞新输入的入口。「跑着跑着来了新图」目前没有入口。

另外 `flatten_messages`(`adapters.py:56-59`)把每个请求塌缩成 `(files…, text)`，丢掉了文本与文件的相对顺序，所以布局固定为 `[text前缀][所有模态][text后缀]`，「图1 说明 图2 说明」这种交错表达不了。

---
