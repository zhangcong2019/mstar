"""Paged attention backend built on ``torch.nn.functional.scaled_dot_product_attention``.

FlashInfer is CUDA-only, so on Intel XPU (and CPU) the default
``FlashInferCacheManager`` cannot run at all. This backend implements the same
``BatchedCacheManager`` contract over the *same* paged KV layout

    kv_cache[layer] -> [max_pages, 2, page_size, num_kv_heads, head_dim]

using only stock PyTorch ops, so nothing else in the engine — allocator, page
tables, cache labels, snapshots, store flushes — has to change.

Planning is deliberately identical to the FlashInfer path: it calls the shared
``BatchedCacheManager._alloc_and_index`` to grow page tables and
``compute_token_page_map`` to resolve each new token's paged slot. The only
divergence is execution: instead of handing the page table to a fused kernel,
``run_attention`` gathers each request's contiguous K/V view out of the paged
cache and issues one SDPA call per request.

Performance note: this is meaningfully slower than FlashInfer. The gather
materializes each request's full context, and batches run as a Python loop
(mstar batches here are 1-4 requests). A padded single-SDPA batch with a
key-padding mask is the obvious optimization if profiles ever justify it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from mstar.engine.cache_manager import BatchedCacheManager, BatchedCfgInfo, _PlanState
from mstar.utils.flashinfer_utils import compute_token_page_map

logger = logging.getLogger(__name__)


@dataclass
class _SDPAPlan:
    """Everything ``run_attention`` needs, computed once per plan call.

    Stored on ``_PlanState.sdpa``.
    """
    # Per-token destination in the paged cache, for the KV write.
    token_to_page: torch.Tensor      # [total_new_tokens], long
    token_to_cache: torch.Tensor     # [total_new_tokens], long
    # Per-batch-entry query token span, as offsets into the packed q/k/v.
    qo_indptr: list[int]             # [n_entries + 1]
    # Per-batch-entry page table (list of page ids) and total context length.
    pages_per_entry: list[list[int]]
    kv_lens: list[int]
    is_causal: bool
    dtype: torch.dtype


class XPUSDPACacheManager(BatchedCacheManager):
    """Paged attention via SDPA. Used on XPU/CPU where FlashInfer is absent."""

    def plan_attention(
        self,
        seq_lens: list[int] | None = None,
        dtype: torch.dtype | None = None,
        is_causal=True,
        write_store: bool = True,
        label: str | None = None,
        **kwargs,
    ):
        """Allocate pages and resolve the KV write map for one step.

        Planning hints for other backends arriving via ``**kwargs`` (e.g.
        ``dense_gen``) are ignored, matching ``FlashInferCacheManager``.
        """
        assert self.kv_cache is not None
        self._batched_cfg_info = None

        # Default to the dtype the cache was allocated in — the KV write casts
        # to this, and hardcoding bf16 would break fp32 models.
        if dtype is None:
            dtype = self.kv_cache.dtype

        effective_label = label if label is not None else self._active_label()
        alloc = self._alloc_and_index(seq_lens, effective_label)

        ps = self._plan_states.get(effective_label)
        if ps is None:
            ps = _PlanState()
            self._plan_states[effective_label] = ps

        ps.sdpa = self._build_plan(alloc, is_causal=is_causal, dtype=dtype)
        ps.seq_lens = seq_lens
        ps.write_store = write_store
        # Belt-and-braces: this label is now planned dense-SDPA, so make sure
        # no stale FlashInfer/dense_gen plan can be picked up for it.
        ps.wrapper = None
        ps.dense_gen = None

    def plan_attention_batched_cfg(
        self,
        labels: list[str],
        seq_lens: list[int] | dict[str, list[int]],
        is_causal: bool = False,
        write_store: bool = False,
        dtype=torch.bfloat16,
        combined_label: str = "_cfg_batched",
        **kwargs,
    ):
        """Plan one SDPA batch spanning several cache labels.

        See ``BatchedCacheManager.plan_attention_batched_cfg`` for the contract.
        Each (label, request) pair is one entry, in ``labels`` order.
        """
        assert self.kv_cache is not None
        if isinstance(seq_lens, list):
            seq_lens = {key: seq_lens for key in labels}

        self._batched_cfg_info = BatchedCfgInfo(per_label_seq_len=seq_lens)

        alloc, combined_seq_lens = self._alloc_and_index_multi(labels, seq_lens)

        ps = self._plan_states.get(combined_label)
        if ps is None:
            ps = _PlanState()
            self._plan_states[combined_label] = ps

        ps.sdpa = self._build_plan(alloc, is_causal=is_causal, dtype=dtype)
        ps.seq_lens = combined_seq_lens
        ps.write_store = write_store
        ps.wrapper = None
        ps.dense_gen = None

    def _build_plan(self, alloc, is_causal: bool, dtype: torch.dtype) -> _SDPAPlan:
        """Turn a ``PagedAllocIndex`` into the tensors run_attention consumes."""
        page_size = self.kv_cache_config.page_size

        qo_indptr = torch.tensor(alloc.qo_indptr, dtype=torch.int32)
        paged_kv_indptr = torch.tensor(alloc.paged_kv_indptr, dtype=torch.int32)
        paged_kv_indices = torch.tensor(alloc.paged_kv_indices, dtype=torch.int32)
        paged_kv_last_page_len = torch.tensor(
            alloc.paged_kv_last_page_len, dtype=torch.int32
        )

        token_to_page, token_to_cache = compute_token_page_map(
            qo_indptr=qo_indptr,
            paged_kv_indptr=paged_kv_indptr,
            paged_kv_indices=paged_kv_indices,
            paged_kv_last_page_len=paged_kv_last_page_len,
            page_size=page_size,
            device=self.device,
        )

        # Slice the flat page list back into one list per batch entry. Kept as
        # Python lists (batch is small) so the per-entry gather below can index
        # the cache directly without a second device round-trip.
        indptr = alloc.paged_kv_indptr
        pages_per_entry = [
            alloc.paged_kv_indices[indptr[i]:indptr[i + 1]]
            for i in range(len(indptr) - 1)
        ]

        return _SDPAPlan(
            token_to_page=token_to_page,
            token_to_cache=token_to_cache,
            qo_indptr=alloc.qo_indptr,
            pages_per_entry=pages_per_entry,
            kv_lens=alloc.kv_lens,
            is_causal=is_causal,
            dtype=dtype,
        )

    @torch.compiler.disable
    def run_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer_idx: int | None = None,
    ) -> torch.Tensor:
        """Write K/V to the paged cache, then attend over it with SDPA.

        Args:
            q: ``[total_new_tokens, num_qo_heads, head_dim]``
            k, v: ``[total_new_tokens, num_kv_heads, head_dim]``

        Returns:
            ``[total_new_tokens, num_qo_heads, head_dim]``, in ``q``'s dtype.
        """
        if layer_idx is None:
            layer_idx = self.layer_idx

        orig_dtype = q.dtype
        label = self._active_label()
        ps = self._plan_states[label]

        assert self.kv_cache is not None
        plan: _SDPAPlan = ps.sdpa
        assert plan is not None, f"run_attention before plan_attention on {label!r}"

        cache_layer = self.kv_cache[layer_idx]

        # KV write — identical indexing to FlashInferPrefillWrapper.set_kv_cache.
        n = plan.token_to_page.shape[0]
        cache_layer[plan.token_to_page, 0, plan.token_to_cache] = k[:n].to(plan.dtype)
        cache_layer[plan.token_to_page, 1, plan.token_to_cache] = v[:n].to(plan.dtype)

        if self.auto_write_store and ps.write_store:
            for req_id in self.request_ids:
                self.alloc_manager.flush_to_store(
                    req_id, label=label, layers=layer_idx
                )

        q = q.to(plan.dtype)
        outputs = []
        for i, (pages, kv_len) in enumerate(
            zip(plan.pages_per_entry, plan.kv_lens, strict=True)
        ):
            start, end = plan.qo_indptr[i], plan.qo_indptr[i + 1]
            if end == start:
                continue
            outputs.append(
                self._attend_one(
                    q=q[start:end],
                    cache_layer=cache_layer,
                    pages=pages,
                    kv_len=kv_len,
                    is_causal=plan.is_causal,
                )
            )

        out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        return out.to(orig_dtype)

    def _attend_one(
        self,
        q: torch.Tensor,
        cache_layer: torch.Tensor,
        pages: list[int],
        kv_len: int,
        is_causal: bool,
    ) -> torch.Tensor:
        """Attention for one batch entry over its slice of the paged cache.

        ``q`` is ``[q_len, num_qo_heads, head_dim]``; the return has the same
        shape. GQA is handled by SDPA's ``enable_gqa`` (Pi0.5 is 8 query heads
        over 1 KV head), so K/V are never materialized at query-head width.
        """
        page_idx = torch.tensor(pages, dtype=torch.long, device=cache_layer.device)
        # [n_pages, 2, page_size, H_kv, D] -> [2, n_pages * page_size, H_kv, D]
        gathered = cache_layer[page_idx]
        kv = gathered.transpose(0, 1).reshape(2, -1, *gathered.shape[-2:])
        k = kv[0, :kv_len]
        v = kv[1, :kv_len]

        # SDPA wants [batch, heads, seq, dim].
        q_b = q.transpose(0, 1).unsqueeze(0)
        k_b = k.transpose(0, 1).unsqueeze(0)
        v_b = v.transpose(0, 1).unsqueeze(0)

        attn_mask = None
        if is_causal:
            # SDPA's is_causal=True anchors the mask top-left, which is only
            # right when q_len == kv_len. Whenever the query is a suffix of an
            # existing context (any decode step) the mask has to be anchored
            # bottom-right instead, so build it explicitly: query token i sits
            # at absolute position kv_len - q_len + i and may see every key up
            # to and including that position.
            q_len = q_b.shape[-2]
            rows = torch.arange(q_len, device=q.device) + (kv_len - q_len)
            cols = torch.arange(kv_len, device=q.device)
            attn_mask = (cols.unsqueeze(0) <= rows.unsqueeze(1)).view(1, 1, q_len, kv_len)

        out = F.scaled_dot_product_attention(
            q_b, k_b, v_b, attn_mask=attn_mask, enable_gqa=True,
        )
        return out.squeeze(0).transpose(0, 1)
