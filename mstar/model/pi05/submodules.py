"""NodeSubmodule wrappers for the Pi0.5 model nodes.

Two submodules:
  Pi05ViTEncoderSubmodule -- SigLIP vision encoder for camera images.
  Pi05LLMSubmodule        -- combined PaliGemma + action expert. Dispatches by
                             graph_walk between prefill (PaliGemma writes the
                             prefix KV cache) and action_gen (action expert
                             reads the frozen prefix KV cache and runs the
                             full num_flow_steps Euler flow-matching loop,
                             unrolled so one call = one CUDA graph replay).
"""

import logging
import math
import os
from typing import Any

import torch
from torch import nn

from mstar.communication.tensors import NameToTensorList
from mstar.conductor.request_info import CurrentForwardPassInfo
from mstar.engine.base import NodeBatch
from mstar.engine.cache_manager import BatchedCacheManager
from mstar.engine.cuda_graph_config import BasicBatchedCudaGraphConfig, FlashInferPackedCudaGraphConfig
from mstar.model.pi05.components.action_expert import Pi05ActionExpert, Pi05TimeMLP
from mstar.model.pi05.components.flow_matching import sincos_timestep_embedding
from mstar.model.pi05.components.paligemma import Pi05PaliGemmaExpert
from mstar.model.pi05.components.siglip import Pi05SiglipEncoder
from mstar.model.pi05.config import Pi05Config
from mstar.model.pi05.kernels.image_normalize import normalize_float_images
from mstar.model.submodule_base import ARNodeInputs, ARNodeSubmodule, ModelInputsFromEngine, NodeInputs, NodeSubmodule

logger = logging.getLogger(__name__)


class Pi05ViTEncoderSubmodule(NodeSubmodule):
    """SigLIP encoder for camera images.

    Receives raw image tensors of shape ``(num_cameras, 3, H, W)`` per request
    in ``image_inputs``. Resizes/normalizes them to the SigLIP input format,
    runs SigLIP, and emits ``img_emb`` of shape
    ``(num_cameras * tokens_per_image, hidden_size)`` for the LLM node.
    """

    def __init__(self, encoder: Pi05SiglipEncoder, config: Pi05Config):
        super().__init__()
        self.encoder = encoder
        self.config = config

    def to(self, *args, **kwargs):
        """Override ``to()`` to always keep the SigLIP vision tower and
        connector in float32, matching lerobot's
        ``to_bfloat16_for_selected_params`` which explicitly preserves
        ``vision_tower`` and ``multi_modal_projector`` in fp32.

        Running SigLIP in bf16 produces ~64 abs delta on the image features
        (27-layer vision transformer accumulates bf16 rounding), which then
        propagates through the prefix KV cache and causes ~0.2 abs delta on
        the final actions — too large for production use.
        """
        # Move to device but FORCE fp32 for all parameters.
        # First apply the standard .to() for device placement:
        result = super().to(*args, **kwargs)
        # Then upcast all parameters back to fp32:
        for param in result.parameters():
            param.data = param.data.to(torch.float32)
        for buf in result.buffers():
            if buf.is_floating_point():
                buf.data = buf.data.to(torch.float32)
        return result

    def _prepare_one(self, images: torch.Tensor) -> torch.Tensor:
        """Resize one request's stack of camera images with aspect-preserving
        letterbox padding.

        Matches openpi's ``image_tools.resize_with_pad_torch`` exactly:
        the longer dimension is scaled to the target size, the shorter
        dimension is scaled proportionally, and the result is padded with
        ``-1`` (the float32 normalized "black" value) to reach the target
        resolution.

        Accepted input encodings (auto-detected by dtype + value range):
          * ``uint8`` in ``[0, 255]`` — typical raw decoded image
          * ``float`` in ``[0, 1]`` — what mstar's ``data_worker`` hands over
            after dividing decoded uint8 frames by 255
          * ``float`` in ``[-1, 1]`` — already-normalized form used by the
            unit/integration tests that bypass the data_worker
        Anything else falls back to a simple float32 cast and assumes the
        caller knows what they're doing.
        """
        if images.dim() == 3:
            # [C, H, W] -- single camera; add a leading camera dim.
            images = images.unsqueeze(0)
        if images.dim() != 4:
            raise ValueError(
                f"Expected images shape [num_cameras, C, H, W], got {tuple(images.shape)}"
            )

        if images.dtype == torch.uint8:
            # uint8 [0, 255] → float32 [-1, 1]
            images = images.to(torch.float32) / 127.5 - 1.0
        else:
            # normalize_float_images detects [0,1] vs [-1,1] and rescales
            # entirely on the GPU — no CPU–GPU sync (replaces the two
            # float(images.min()) / float(images.max()) calls that were here).
            images = normalize_float_images(images.to(torch.float32))

        target_h = target_w = self.config.vit_image_size
        _, _, cur_h, cur_w = images.shape

        if (cur_h, cur_w) == (target_h, target_w):
            return images.clamp(-1.0, 1.0)

        # Aspect-preserving resize: scale by max(cur/target).
        ratio = max(cur_w / target_w, cur_h / target_h)
        resized_h = int(cur_h / ratio)
        resized_w = int(cur_w / ratio)
        resized = nn.functional.interpolate(
            images, size=(resized_h, resized_w), mode="bilinear", align_corners=False
        ).clamp(-1.0, 1.0)

        # Symmetric pad with -1.0 (float32 "black" in the [-1, 1] convention).
        pad_h0, rem_h = divmod(target_h - resized_h, 2)
        pad_h1 = pad_h0 + rem_h
        pad_w0, rem_w = divmod(target_w - resized_w, 2)
        pad_w1 = pad_w0 + rem_w
        return nn.functional.pad(
            resized, (pad_w0, pad_w1, pad_h0, pad_h1), mode="constant", value=-1.0
        )

    def can_batch(
        self,
        batch: NodeBatch,
        model_inputs: list[NodeInputs],
    ) -> bool:
        """Batch when all requests share the same number of cameras.

        If camera counts differ, fall back to sequential execution.
        """
        if not model_inputs:
            return False
        first_num_cameras = model_inputs[0].tensor_inputs["pixel_values"].shape[0]
        return all(
            inp.tensor_inputs["pixel_values"].shape[0] == first_num_cameras
            for inp in model_inputs
        )

    def get_cuda_graph_configs(self, device: torch.device, tp_world_size: int = 1) -> list:
        """CUDA graph capture config for the SigLIP encoder.

        Captures the batched encoder forward for bs ∈ [1, 2, 4] during the
        'prefill' walk. Each capture slot holds one request's pixel_values:
        (num_cameras, 3, H, W). preprocess() stacks them to (bs, num_cameras,
        3, H, W) so shape[0] == bs, satisfying StatelessCudaGraphRunner's
        leading-dim == bs requirement.

        compile=False because warmup() already applies torch.compile to
        forward_batched; _capture_one captures the compiled callable directly.
        """
        from mstar.engine.cuda_graph_config import BasicBatchedCudaGraphConfig
        H = W = self.config.vit_image_size
        num_cameras = self.config.num_cameras
        return [
            BasicBatchedCudaGraphConfig(
                capture_graph_walk="prefill",
                single_request_inputs=ARNodeInputs(
                    input_seq_len=0,  # not used by StatelessCudaGraphRunner
                    tensor_inputs={
                        "pixel_values": torch.zeros(
                            num_cameras, 3, H, W,
                            device=device, dtype=torch.float32,
                        )
                    },
                ),
                capture_batch_sizes=[1],
                compile=False,
            )
        ]

    def prepare_inputs(
        self,
        graph_walk: str,
        fwd_info: CurrentForwardPassInfo,
        inputs: NameToTensorList,
        **kwargs
    ) -> NodeInputs:
        return NodeInputs(tensor_inputs={"pixel_values": self._prepare_one(
            inputs["image_inputs"][0]
        )})

    def preprocess(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        inputs: list[NodeInputs],
    ) -> dict[str, torch.Tensor | Any]:
        # Stack images across requests: (bs, num_cameras, 3, H, W).
        # Leading dim == bs satisfies StatelessCudaGraphRunner's shape validation,
        # and forward_batched flattens it back before the encoder call.
        all_images = [inp.tensor_inputs["pixel_values"] for inp in inputs]
        pixel_values = torch.stack(all_images, dim=0)
        return {"pixel_values": pixel_values}

    @torch.amp.autocast("cuda", enabled=False)
    def forward(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        pixel_values: torch.Tensor,
        **kwargs # coming from preprocess output
    ) -> NameToTensorList:
        # pixel_values: (1, num_cameras, 3, H, W) from stacked preprocess
        # (sequential path always has bs=1). Flatten to (num_cameras, 3, H, W)
        # before the encoder.
        # Disable autocast so SigLIP runs in fp32, matching lerobot's
        # to_bfloat16_for_selected_params which keeps vision_tower +
        # multi_modal_projector in float32.
        pv = pixel_values.flatten(0, 1)
        features = self.encoder(pv.float())
        # features: [num_cameras, tokens_per_image, hidden]
        # Flatten the camera dimension into the token sequence so the LLM sees
        # a single contiguous sequence of image tokens per request.
        flat = features.reshape(-1, features.shape[-1])
        return {"img_emb": [flat]}

    @torch.amp.autocast("cuda", enabled=False)
    def forward_batched(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        pixel_values: torch.Tensor,
        **kwargs,
    ) -> dict[str, NameToTensorList]:
        """Batched SigLIP encode for a homogeneous-camera-count batch.

        Args:
            pixel_values: (bs, num_cameras, 3, H, W) — stacked by preprocess().

        Returns:
            Per-request dict: {rid: {"img_emb": [features_for_this_request]}}.
            Each ``img_emb`` tensor has shape (num_cameras * tokens_per_image, hidden_size).
        """
        bs, num_cameras = pixel_values.shape[:2]
        # Flatten to (bs * num_cameras, 3, H, W) for the HF encoder.
        pv = pixel_values.flatten(0, 1)
        features = self.encoder(pv.float())
        # features: (bs * num_cameras, tokens_per_image, hidden_size)
        tokens_per_image, hidden = features.shape[1], features.shape[2]
        # Reshape to (bs, num_cameras * tokens_per_image, hidden_size) so
        # each request gets a single contiguous image-token sequence.
        features = features.reshape(bs, num_cameras * tokens_per_image, hidden)
        return {
            rid: {"img_emb": [features[i]]}
            for i, rid in enumerate(engine_inputs.request_ids)
        }


class Pi05LLMSubmodule(ARNodeSubmodule):
    """Combined PaliGemma prefix expert + action expert.

    Dispatches by graph_walk:
      - ``prefill``:    PaliGemma forwards over the prefix
                        ``[image_tokens, language_tokens, state_tokens]`` and
                        writes the KV cache.
      - ``action_gen``: action expert runs one Euler step of flow-matching
                        denoising over the action suffix, attending to the
                        frozen prefix KV cache. The current ``noisy_actions``
                        and ``timestep_index`` cycle through the loop via
                        loop-back graph edges; on the final iteration the
                        denoised action tensor is emitted as ``action_output``.
    """

    # Parameter name fragments whose weights must stay in float32 even when
    # the rest of the model is bf16. Matches lerobot's
    # ``to_bfloat16_for_selected_params`` — keeping norms in fp32 prevents
    # the per-layer precision loss that otherwise compounds across 18 layers
    # and causes ~0.2 abs delta on the final actions.
    _FLOAT32_PARAM_SELECTORS = (
        "input_layernorm",
        "post_attention_layernorm",
        ".norm.",   # final RMSNorm / adaRMS norm
    )

    # For the default image size and a simple text prompt, one request is about 400 tokens
    PREFILL_TOKEN_BUCKETS = [512, 1024, 1800] # 2048 was giving OOM
    PREFILL_CAPTURE_BATCH_SIZES = [1, 2, 4]
    ACTION_GEN_CAPTURE_BATCH_SIZES = [1, 2, 4]

    def __init__(
        self,
        embed_tokens: nn.Embedding,
        paligemma: Pi05PaliGemmaExpert,
        action_expert: Pi05ActionExpert,
        action_in_proj: nn.Linear,
        action_out_proj: nn.Linear,
        time_mlp: Pi05TimeMLP,
        config: Pi05Config,
    ):
        super().__init__()
        self.embed_tokens = embed_tokens
        self.paligemma = paligemma
        self.action_expert = action_expert
        self.action_in_proj = action_in_proj
        self.action_out_proj = action_out_proj
        self.time_mlp = time_mlp
        self.config = config
        # Prefix embedding scales. Images enter UNSCALED; text gets exactly one
        # factor of ``sqrt(hidden_size)``. Both are fixed by the checkpoint's
        # convention, and both are easy to get wrong by reading lerobot's
        # source without running it — the source lines say ``* sqrt(H)`` in
        # places where the net effect is not ``* sqrt(H)``:
        #
        #   * Images: lerobot's ``embed_image`` does multiply by ``sqrt(H)``,
        #     but only to cancel a ``/ sqrt(H)`` that transformers applies
        #     inside ``get_image_features`` (transformers 5.3.0,
        #     models/paligemma/modeling_paligemma.py:267-276). openpi instead
        #     DELETED that division and does not multiply
        #     (openpi/src/openpi/models_pytorch/gemma_pytorch.py:84-85). Net
        #     result on both sides: the bare projector output. Our
        #     ``Pi05SiglipEncoder.forward`` returns ``connector(features)``
        #     with no division (components/siglip.py:53-56), so the correct
        #     multiplier here is 1.0.
        #
        #   * Text: lerobot's ``embed_prefix`` applies one ``sqrt(H)`` on top
        #     of ``embed_language_tokens``. Whether that inner call ALSO
        #     scales depends on the transformers version — HF's
        #     ``GemmaTextScaledWordEmbedding`` multiplies internally, in which
        #     case the effective factor would be ``H``. On the pinned version
        #     it does NOT: measured against real weights,
        #     ``embed_language_tokens(tokens) / nn.Embedding(tokens) == 1.0``
        #     exactly, and ``embed_prefix_text / embed_language_tokens ==
        #     sqrt(H)``. Our ``embed_tokens`` is a plain ``nn.Embedding``, so
        #     one ``sqrt(H)`` is the whole story.
        #
        # Do not re-derive these by reading lerobot alone; fit them against
        # running weights. A least-squares fit of mstar's raw output onto
        # lerobot's ``embed_prefix``, split into image and text rows, returns
        # 1.0000 and 45.2548 (= sqrt(2048)) respectively.
        #
        # Getting these wrong is easy to miss: a per-token scalar is erased
        # from every layer's *inputs* by RMSNorm, so layer 0 K/V still matches
        # a correct reference bit-for-bit and only layer 1 onward diverges via
        # the un-normalized residual stream. Pinned by
        # test/pi05/test_prefix_embed_scales.py; the version-dependence above
        # is guarded at runtime by ``assert_openpi_image_convention`` /
        # ``assert_openpi_prefix_conventions`` in
        # test/pi05/probe_mstar_vs_lerobot.py.
        self._image_embed_scale = 1.0
        self._text_embed_scale = math.sqrt(config.hidden_size)

        # Lazily allocated on first action Euler step, sized for the largest
        # captured batch. sincos_timestep_embedding fully overwrites this buffer
        # every step, so torch.empty suffices (no zeroing needed).
        self._fraction: torch.Tensor | None = None
        self._time_emb_buffer: torch.Tensor | None = None

    def to(self, *args, **kwargs):
        """Apply standard ``to()`` then upcast norm parameters back to fp32.

        Matches lerobot's ``to_bfloat16_for_selected_params`` which keeps
        ``input_layernorm``, ``post_attention_layernorm``, and ``model.norm``
        in float32 while the rest of the transformer runs in bfloat16.
        """
        result = super().to(*args, **kwargs)
        for name, param in result.named_parameters():
            if any(sel in name for sel in self._FLOAT32_PARAM_SELECTORS):
                param.data = param.data.to(torch.float32)
        return result

    def can_batch(
        self,
        batch: NodeBatch,
        model_inputs: list[NodeInputs],
    ) -> bool:
        """Pi0.5 supports batched execution for both graph walks.

        - ``prefill``: prefix embeddings are concatenated across requests and
          processed in a single PaliGemma forward with batched FlashInfer
          attention. Each request can have a different prefix length (different
          text prompt lengths).
        - ``action_gen``: the whole denoise loop runs inside one node
          execution, and ``_euler_step`` takes a per-request ``[N]`` timestep
          anyway, so suffix tokens can be concatenated and processed in a
          single action expert forward regardless of where each request is.
          (The old rationale here — "the Loop primitive guarantees a shared
          Euler iteration" — was never true: Loop is deepcopied per request,
          see mstar/graph/node_manager_utils.py.)
        """
        return True

    def get_needed_cache_labels(
        self,
        graph_walk: str,
        per_request_info: dict[str, CurrentForwardPassInfo],
    ) -> list[str] | None:
        return ["main"]

    def _get_timestep_emb_fraction(self) -> torch.Tensor:
        if self._fraction is not None:
            return self._fraction
        device = self.get_device()
        dim = self.config.action_hidden_size
        half = dim // 2
        # Geometric progression of frequencies between min_period and max_period.
        # Use float64 for the frequency computation to match the openpi reference;
        # bf16 has only ~3 digits of precision and rounds higher-frequency
        # components, which compounds through time_mlp -> adaRMS -> 18 layers.
        self._fraction = torch.linspace(
            0.0, 1.0, half, device=device,
            dtype=torch.float64
        )
        return self._fraction

    def _get_time_emb_buffer(self, bs: int) -> torch.Tensor:
        """Return a pre-allocated slice of shape (bs, num_flow_steps, hidden).

        Allocated once at the largest capture batch size (float32, matching
        noisy_actions dtype). sincos_timestep_embedding fully overwrites its
        slice every step, so no zeroing is needed — torch.empty suffices.

        One row per Euler step, not one shared row: the denoise loop is
        unrolled inside a single CUDA graph capture, so all
        ``num_flow_steps`` writes live in the same graph. A shared row would
        make step i's ``time_mlp`` read race step i+1's write — safe in
        practice (kernels in a graph are ordered), but only implicitly, and
        not at all under torch.compile in eager mode. Giving each step its
        own row removes the hazard entirely for ~10 * bs * hidden floats.

        Batch stays the LEADING dim (steps go second) because the graph
        runner interns preprocess outputs into a shared static buffer sized
        by the largest capture batch and re-slices smaller batches along
        dim 0 only — CudaGraphRunner._intern_static_buffer hard-fails if the
        trailing dims differ between buckets. So step-major layout would
        break capture at bs<4.
        """
        max_bs = max(self.ACTION_GEN_CAPTURE_BATCH_SIZES)
        if self._time_emb_buffer is None:
            self._time_emb_buffer = torch.empty(
                max_bs, self.config.num_flow_steps, self.config.action_hidden_size,
                device=self.get_device(),
                dtype=torch.float32,
            )
        return self._time_emb_buffer[:bs]

    def _embed_tokens_scaled(self, ids: torch.Tensor) -> torch.Tensor:
        emb = self.embed_tokens(ids)
        return emb * self._text_embed_scale

    def get_cuda_graph_configs(
        self, device: torch.device, tp_world_size: int = 1,
    ) -> list[BasicBatchedCudaGraphConfig | FlashInferPackedCudaGraphConfig]:
        # Debug escape hatch: run the whole node eagerly. Capture failures are
        # silent (the runner logs a warning and falls back), so when server
        # output diverges from a component-level reference this is the only
        # way to tell "the graphs are wrong" from "the math underneath them is
        # wrong" without editing code. Not used in production.
        if os.environ.get("MSTAR_PI05_DISABLE_CUDA_GRAPHS", "0") == "1":
            logger.warning(
                "MSTAR_PI05_DISABLE_CUDA_GRAPHS=1 — skipping all Pi0.5 LLM graph "
                "capture; prefill and action_gen will run eager. Debug only."
            )
            return []

        # Visibility check: log the shape that's about to be captured so it's
        # easy to confirm yaml-level Pi05Config overrides (e.g. action_horizon
        # for the DROID variant) flowed all the way through. The values here
        # are read directly from self.config — same source as the nn.Linear
        # weight shapes — so they're guaranteed consistent.
        logger.info(
            "Pi05LLMSubmodule.get_cuda_graph_configs: capturing 'action_gen' "
            "graph with input_seq_len=%d, noisy_actions=(%d, %d), batch_sizes=[1,2,4] "
            "(all %d denoising iters are unrolled INSIDE this captured graph, so "
            "num_flow_steps is baked in at capture time; denoising count is "
            "independent of horizon)",
            self.config.action_horizon,
            self.config.action_horizon, self.config.action_dim,
            self.config.num_flow_steps,
        )
        prefill_packed = {
            num_tokens: {
                "prefix_embs": torch.zeros(num_tokens, self.config.hidden_size, device=device)
            }
            for num_tokens in self.PREFILL_TOKEN_BUCKETS
        }
        return [
            # Action generation always has latents of the same size, so it is a similar
            # paradigm to AR decode and can use the batched cuda graphs
            BasicBatchedCudaGraphConfig(
                capture_graph_walk="action_gen", requires_cfg=False, labels=["main"],
                single_request_inputs=ARNodeInputs(
                    input_seq_len=self.config.action_horizon,
                    tensor_inputs={
                        "noisy_actions": torch.zeros(
                            self.config.action_horizon, self.config.action_dim, device=device
                        ),
                        "ts": torch.zeros(1, device=device, dtype=torch.long)
                    }
                ),
                capture_batch_sizes=self.ACTION_GEN_CAPTURE_BATCH_SIZES,
                # REQUIRED: every Euler step re-reads a FROZEN prefix and rewrites
                # the same suffix pages (_preprocess_action_gen plans with
                # write_store=False). The runner's post-replay advance_seq_lens()
                # is unconditional — it adds the query length to BOTH seq_len and
                # position_id_start — so leaving it on makes step i+1 attend to
                # action_horizon more cached tokens that were never written, and
                # shifts the suffix RoPE positions by the same amount.
                # See cuda_graph_runner.py:1479-1485.
                advance_seq_lens=False,
                # NOT declaring ``causal_attention`` here is deliberate, even
                # though _preprocess_action_gen plans is_causal=False and
                # declaring it would let pre_plan_for_batch move this walk's
                # ~1.7 ms plan off the critical path. Causality is only half of
                # what the pre-plan would have to reproduce: this walk also
                # plans ``write_store=False`` (frozen prefix, suffix pages
                # rewritten every Euler step), and pre_plan_for_batch has no
                # write_store surface — it would plan write_store=True and
                # allocate/advance store pages the real plan never asked for.
                # Leaving it undeclared makes the pre-plan refuse this walk and
                # plan inline, which is correct. Declare it only together with a
                # write_store surface on pre_plan_for_batch.
            ),
            FlashInferPackedCudaGraphConfig(
                capture_graph_walk="prefill",
                packed_seq_len_to_inputs=prefill_packed,
                requires_cfg=False,
                labels=["main"],
                compile=True,
                causal_attention=False,
                capture_batch_sizes=self.PREFILL_CAPTURE_BATCH_SIZES,
            ),
        ]

    def prepare_inputs(
        self,
        graph_walk: str,
        fwd_info: CurrentForwardPassInfo,
        inputs: NameToTensorList,
        **kwargs
    ) -> ARNodeInputs:
        if graph_walk == "prefill":
            return self._prepare_inputs_prefill(
                inputs=inputs,
            )
        if graph_walk == "action_gen":
            return self._prepare_inputs_action_gen(
                inputs=inputs,
                fwd_info=fwd_info,
            )
        raise ValueError(f"Unknown Pi0.5 LLM graph walk: {graph_walk!r}")

    def predict_input_seq_lens(self, batch) -> list[int] | None:
        """Prefill token counts from input shapes, for packed pre-planning.

        ``_prepare_inputs_prefill`` concatenates ``img_emb`` and the embedded
        ``text_inputs`` along dim 0, so the prefix length is
        ``img_emb.shape[0] + text_ids.shape[0]`` — a function of shapes only,
        even though the embedding *values* aren't known until the vit output
        lands. That's what lets us plan attention on the plan_stream while the
        vit graph is still replaying.

        Only ``prefill`` is answered here: ``action_gen`` is a BASIC_BATCHED
        capture whose per-request length is 1 and is already pre-planned
        through the capture config, and any other walk gets the safe ``None``.
        """
        if batch.graph_walk != "prefill":
            return None
        seq_lens: list[int] = []
        for rid in batch.request_ids:
            tensors = batch.per_request_input_tensors.get(rid) or {}
            img = tensors.get("img_emb") or []
            txt = tensors.get("text_inputs") or []
            if not img or not txt:
                return None
            if img[0].ndim < 1 or txt[0].ndim < 1:
                return None
            seq_lens.append(int(img[0].shape[0]) + int(txt[0].shape[0]))
        return seq_lens or None

    def _prepare_inputs_prefill(
        self,
        inputs: NameToTensorList,
        **kwargs
    ) -> ARNodeInputs:
        # Pi0.5 prefix layout (matches lerobot's embed_prefix):
        #   [image_tokens, language_tokens]
        # The robot state is *not* a separate token stream — it has already
        # been formatted as a decimal-string suffix on the language prompt
        # by ``Pi05Model.process_prompt``, then tokenized by the PaliGemma
        # tokenizer. So the LLM only consumes ``img_emb`` + ``text_inputs``.
        #
        # IMPORTANT: lerobot's ``embed_prefix`` scales BOTH the image features
        # (after the multi_modal_projector) and the language token embeddings
        # by ``sqrt(hidden_size)``. We mirror that here. Without the image
        # scaling the SigLIP tokens come in ~sqrt(2048)≈45x too small relative
        # to the language tokens and the action expert sees a wildly wrong
        # prefix. (The standalone test_pi05_model_loaded_via_remapper_matches_
        # lerobot integration test missed this because it bypasses
        # _preprocess_prefill and feeds in lerobot's pre-scaled embed_prefix
        # output directly.)

        img_emb = inputs["img_emb"][0] * self._image_embed_scale
        text_ids = inputs["text_inputs"][0]
        text_emb = self._embed_tokens_scaled(text_ids)
        prefix_emb = torch.cat([img_emb, text_emb], dim=0)
        seq_len = prefix_emb.shape[0]

        return ARNodeInputs(input_embeds=prefix_emb, input_seq_len=seq_len)

    def _prepare_inputs_action_gen(
        self,
        fwd_info: CurrentForwardPassInfo,
        inputs: NameToTensorList,
        **kwargs
    ) -> ARNodeInputs:
        device = self.get_device()
        action_horizon = self.config.action_horizon
        action_dim = self.config.action_dim

        if "noisy_actions" not in inputs or len(inputs["noisy_actions"]) == 0:
            generator = torch.Generator(device=device).manual_seed(fwd_info.random_seed)
            noisy = torch.randn(
                action_horizon, action_dim, device=device, generator=generator
            )
            ts = torch.zeros(1, device=device, dtype=torch.long)
        else:
            # Dead path since the denoise loop moved inside the node
            # (Loop max_iters=1, so there is never a previous iteration to
            # take noisy_actions from). Kept as a cheap revert path for
            # max_iters=num_flow_steps; delete along with the loop-back
            # GraphEdges once the unrolled version has soaked.
            noisy = inputs["noisy_actions"][0]
            ts = inputs["timestep_index"][0]

        seq_len = action_horizon
        return ARNodeInputs(input_seq_len=seq_len,
                            tensor_inputs={
                                "noisy_actions": noisy,
                                "ts": ts
                            })


    def preprocess(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        inputs: list[ARNodeInputs],
    ) -> dict[str, torch.Tensor | Any]:

        if graph_walk == "prefill":
            return self._preprocess_prefill(
                inputs=inputs,
                cache_manager=engine_inputs.cache_manager,
            )
        if graph_walk == "action_gen":
            return self._preprocess_action_gen(
                inputs=inputs,
                cache_manager=engine_inputs.cache_manager,
            )

    def _preprocess_prefill(
        self,
        inputs: list[ARNodeInputs],
        cache_manager: BatchedCacheManager,
    ) -> dict[str, torch.Tensor | Any]:
        per_request_seqs = [inp.input_embeds for inp in inputs]
        prefix_embs = torch.cat(per_request_seqs, dim=0)
        seq_lens = [inp.input_seq_len for inp in inputs]

        # Bidirectional attention over the prefix; PaliGemma is a prefix-LM.
        cache_manager.plan_attention(
            seq_lens=seq_lens, is_causal=False, label="main", dtype=torch.bfloat16
        )
        cache_manager.plan_rope(seq_lens=seq_lens, pos_ids=None, label="main")

        return {"prefix_embs": prefix_embs}

    def _preprocess_action_gen(
        self,
        inputs: list[ARNodeInputs],
        cache_manager: BatchedCacheManager,
    ) -> dict[str, torch.Tensor | Any]:
        seq_lens = [inp.input_seq_len for inp in inputs]

        # The action suffix attends to the frozen prefix KV cache. We pass
        # write_store=False so the cache is read-only during all 10 iterations.
        cache_manager.plan_attention(
            seq_lens=seq_lens,
            is_causal=False,
            label="main",
            write_store=False,
            dtype=torch.bfloat16
        )
        cache_manager.plan_rope(
            seq_lens=seq_lens, pos_ids=None, label="main"
        )

        # Concatenate noisy_actions across requests for a single forward.
        cat_noisy = torch.cat(
            [inp.tensor_inputs["noisy_actions"] for inp in inputs],
            dim=0
        ) # [N * horizon, action_dim]

        all_ts = torch.cat(
            [inp.tensor_inputs["ts"] for inp in inputs],
            dim=0
        )

        return {
            "noisy_actions": cat_noisy,
            "timestep_index": all_ts,
            "seq_lens": seq_lens,
            "fraction": self._get_timestep_emb_fraction(),
            "time_emb_buffer": self._get_time_emb_buffer(len(inputs))
        }

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        **kwargs # coming from preprocess output
    ) -> NameToTensorList:
        cache_handle=engine_inputs.cache_manager

        if graph_walk == "prefill":
            return self._forward_prefill(cache_handle=cache_handle, **kwargs)
        if graph_walk == "action_gen":
            return self._forward_action_gen(cache_handle=cache_handle, **kwargs)
        raise ValueError(f"Unknown Pi0.5 LLM graph walk: {graph_walk!r}")

    def forward_batched(
        self,
        graph_walk: str,
        engine_inputs: ModelInputsFromEngine,
        **kwargs, # coming from preprocess output
    )  -> dict[str, NameToTensorList]:
        """Batched forward: process all requests in a single transformer pass.

        Called by ``KVCacheEngine._execute_batched`` when ``can_batch()`` returns
        True. ``packed_inputs`` comes from ``preprocess()`` which already
        concatenated per-request tensors and planned attention/RoPE for the
        full batch.
        """

        if graph_walk == "prefill":
            return self._forward_prefill_batched(
                cache_manager=engine_inputs.cache_manager,
                request_ids=engine_inputs.request_ids,
                **kwargs,
            )
        if graph_walk == "action_gen":
            return self._forward_action_gen_batched(
                cache_manager=engine_inputs.cache_manager,
                request_ids=engine_inputs.request_ids,
                **kwargs,
            )
        raise ValueError(f"Batched forward not supported for graph walk: {graph_walk!r}")


    def _forward_prefill_batched(
        self,
        cache_manager: BatchedCacheManager,
        request_ids: list[str],
        prefix_embs: torch.Tensor,
        **kwargs,
    ) -> dict[str, NameToTensorList]:
        """Batched prefill: single PaliGemma forward over concatenated prefixes."""
        cache_manager.set_active_label("main")
        self.paligemma(
            query_sequence=prefix_embs,
            cache_handle=cache_manager,
            write_cache=True,
        )
        # Prefill produces no graph-edge outputs.
        return {rid: {} for rid in request_ids}

    def _forward_action_gen_batched(
        self,
        cache_manager: BatchedCacheManager,
        request_ids: list[str],
        noisy_actions: torch.Tensor,
        timestep_index: torch.Tensor,
        fraction: torch.Tensor,
        time_emb_buffer: torch.Tensor,
        **kwargs
    ) -> dict[str, NameToTensorList]:
        """Batched action_gen: the full denoise loop, then split per-request.

        All ``num_flow_steps`` Euler steps run here, in a plain Python loop
        that is fully unrolled at CUDA-graph capture time. The graph node is
        therefore executed once per request instead of once per Euler step,
        which removes ~9/10 of the framework scheduling round-trips (the
        dominant cost: GPU work per step is ~0.2ms, node dispatch ~2ms).

        This is why the ``action_gen`` graph config sets
        ``advance_seq_lens=False`` — every step re-reads the same frozen
        prefix pages, so seq_lens must not grow across the loop. Attention is
        planned once in ``_preprocess_action_gen`` (outside the graph) and
        reused by all steps.
        """

        horizon = self.config.action_horizon

        next_actions, next_index = noisy_actions, timestep_index
        for step in range(self.config.num_flow_steps):
            next_actions, next_index = self._euler_step(
                next_actions, next_index,
                fraction=fraction,
                time_emb_buffer=time_emb_buffer[:, step],
                cache_handle=cache_manager
            )

        # Split back per-request by horizon.
        result: dict[str, NameToTensorList] = {}
        for i, rid in enumerate(request_ids):
            start = i * horizon
            end = start + horizon
            result[rid] = {
                "noisy_actions": [next_actions[start:end]],
                "timestep_index": [next_index[i:i+1]],
            }
        return result

    def _forward_prefill(
        self,
        prefix_embs: torch.Tensor,
        cache_handle: BatchedCacheManager,
        **kwargs,
    ) -> NameToTensorList:
        if cache_handle is not None:
            cache_handle.set_active_label("main")
        self.paligemma(
            query_sequence=prefix_embs,
            cache_handle=cache_handle,
            write_cache=True,
        )
        return {}

    def _forward_action_gen(
        self,
        noisy_actions,
        timestep_index,
        fraction,
        time_emb_buffer,
        cache_handle: BatchedCacheManager,
        **kwargs,
    ) -> NameToTensorList:
        """Single-request action_gen forward (called from _execute_sequential).

        ``noisy_actions`` and ``timestep_index`` arrive as single-element
        lists from preprocess (to keep the data structure uniform with the
        batched path). We unpack the first element, run the full denoise
        loop, and return the loop-back edges.

        Must stay step-for-step identical to ``_forward_action_gen_batched``:
        the graph walk now runs a single Loop iteration, so whichever path
        executes has to produce the finished actions on its own.
        """
        # Unpack from list form (preprocess always returns lists now).
        if isinstance(noisy_actions, list):
            noisy_actions = noisy_actions[0]
        if isinstance(timestep_index, list):
            timestep_index = timestep_index[0]

        next_actions, next_index = noisy_actions, timestep_index
        for step in range(self.config.num_flow_steps):
            next_actions, next_index = self._euler_step(
                next_actions, next_index,
                fraction=fraction,
                time_emb_buffer=time_emb_buffer[:, step],
                cache_handle=cache_handle
            )
        # We ALWAYS return both loop-back edges, even on the final iteration.
        # The Loop primitive (mstar/graph/base.py:Loop) handles the final-iter
        # swap automatically: it matches the section's output ``noisy_actions``
        # to the Loop's terminal output (also named ``noisy_actions``, but
        # routed to EMIT_TO_CLIENT with ``output_modality="action"``) and
        # filters out the ``timestep_index`` loop-back edge. Same convention
        # BAGEL's image_gen uses for ``latents`` / ``time_index``.
        return {
            "noisy_actions": [next_actions],
            "timestep_index": [next_index],
        }

    def _euler_step(
        self,
        noisy_actions: torch.Tensor,
        timestep_index: torch.Tensor,
        fraction: torch.Tensor,
        time_emb_buffer: torch.Tensor,
        cache_handle: BatchedCacheManager,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One Euler flow-matching step. Shared by sequential and batched paths.

        Args:
            noisy_actions: [horizon, action_dim] (or [total_horizon, action_dim]
                when batched across multiple requests).
            timestep_index: scalar long.
            cache_handle: BatchedCacheManager with attention already planned.

        Returns:
            (next_actions, next_timestep_index) with same shapes as inputs.
        """
        # noisy_actions: [N * horizon, action_dim]
        # timestep_index: [N]

        config = self.config
        num_steps = config.num_flow_steps

        idx = timestep_index.to(noisy_actions.dtype)
        t = 1.0 - idx / num_steps

        time_emb = sincos_timestep_embedding(
            t,
            dim=config.action_hidden_size,
            fraction=fraction,
            output_buffer=time_emb_buffer,
            min_period=config.timestep_min_period,
            max_period=config.timestep_max_period,
        )
        adarms_cond = self.time_mlp(time_emb)

        suffix = self.action_in_proj(noisy_actions)

        if cache_handle is not None:
            cache_handle.set_active_label("main")
        suffix_out = self.action_expert(
            query_sequence=suffix,
            cache_handle=cache_handle,
            adarms_cond=adarms_cond,
        )

        velocity = self.action_out_proj(suffix_out)
        dt = -1.0 / num_steps
        next_actions = noisy_actions + dt * velocity
        next_index = timestep_index + 1
        return next_actions, next_index
