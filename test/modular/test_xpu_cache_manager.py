"""``XPUSDPACacheManager`` — the FlashInfer-free paged attention backend.

Correctness here means two things:

  1. The KV write lands in the right paged slots. Checked by reading the
     cache back through the page table and comparing to what was written.
  2. ``run_attention`` equals dense attention over ``[prefix | new tokens]``,
     for ragged multi-request batches in both the causal and non-causal
     regimes.

The shapes mirror Pi0.5 (``num_qo_heads=8``, ``num_kv_heads=1``,
``head_dim=256`` — so the GQA path is exercised) and the two access patterns
it actually uses: a bidirectional prefill, then a suffix attending a frozen
prefix (``action_gen``). Everything runs on CPU by default so this is CI-safe;
pass ``--device xpu`` shapes through the ``device`` fixture to run it on Arc.
"""

import pytest
import torch
from torch.nn import functional as F

from mstar.communication.tensors import LocalTransferEngine
from mstar.engine.cache_manager import WorkspaceBufferManager, create_cache_manager
from mstar.engine.kv_store import (
    KVCacheConfig,
    PagedAllocationManager,
    StoreWritePolicy,
    TransferEngineInfo,
)
from mstar.engine.xpu_cache_manager import XPUSDPACacheManager

NUM_LAYERS = 2
NUM_QO_HEADS = 8
NUM_KV_HEADS = 1
HEAD_DIM = 256
PAGE_SIZE = 16


def _devices():
    devs = ["cpu"]
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        devs.append("xpu")
    return devs


@pytest.fixture(params=_devices())
def device(request):
    return torch.device(request.param)


def _make(request_ids, device, dtype=torch.float32):
    cfg = KVCacheConfig(
        num_layers=NUM_LAYERS,
        num_kv_heads=NUM_KV_HEADS,
        num_qo_heads=NUM_QO_HEADS,
        head_dim=HEAD_DIM,
        max_seq_len=512,
        max_num_pages=128,
        page_size=PAGE_SIZE,
        attention_backend="xpu_sdpa",
    )
    kv_cache = torch.zeros(
        cfg.num_layers, cfg.max_num_pages, 2, cfg.page_size,
        cfg.num_kv_heads, cfg.head_dim,
        dtype=dtype, device=device,
    )
    alloc = PagedAllocationManager(
        cfg, kv_cache, TransferEngineInfo("h", "h", LocalTransferEngine("h"))
    )
    for rid in request_ids:
        alloc.add_request(rid, ["main"])
    cm = create_cache_manager(
        request_ids=request_ids,
        active_labels_per_request={rid: "main" for rid in request_ids},
        kv_cache=kv_cache,
        alloc_manager=alloc,
        buffer_manager=WorkspaceBufferManager(1024, device),
        kv_cache_config=cfg,
        device=device,
        auto_write_store=False,
    )
    # create_cache_manager honours the configured name; assert it rather than
    # silently testing whatever backend came back.
    assert isinstance(cm, XPUSDPACacheManager)
    return cm, kv_cache


def _qkv(total_tokens, device, dtype=torch.float32, seed=0):
    gen = torch.Generator().manual_seed(seed)
    def r(heads):
        return torch.randn(
            total_tokens, heads, HEAD_DIM, generator=gen, dtype=dtype
        ).to(device)
    return r(NUM_QO_HEADS), r(NUM_KV_HEADS), r(NUM_KV_HEADS)


def test_colocated_non_cuda_cache_skips_cuda_ipc_metadata():
    cfg = KVCacheConfig(
        num_layers=1,
        num_kv_heads=1,
        head_dim=8,
        max_seq_len=16,
        max_num_pages=2,
        page_size=8,
    )
    kv_cache = torch.zeros(1, 2, 2, 8, 1, 8)
    alloc = PagedAllocationManager(
        cfg,
        kv_cache,
        TransferEngineInfo("worker0", "worker0", LocalTransferEngine("worker0")),
    )
    try:
        alloc.add_request("request", ["main"])
        alloc.write_policy = StoreWritePolicy.NEVER

        info = alloc.get_per_label_seq_info("request")

        assert info["main"].latest_kv_transfer_info is None
    finally:
        alloc.cleanup()


def _dense_reference(q, k, v, is_causal):
    """Dense attention over the full [kv_len] context, GQA-expanded."""
    q_b = q.transpose(0, 1).unsqueeze(0)
    k_b = k.transpose(0, 1).unsqueeze(0)
    v_b = v.transpose(0, 1).unsqueeze(0)
    mask = None
    if is_causal:
        q_len, kv_len = q.shape[0], k.shape[0]
        rows = torch.arange(q_len, device=q.device) + (kv_len - q_len)
        cols = torch.arange(kv_len, device=q.device)
        mask = (cols.unsqueeze(0) <= rows.unsqueeze(1)).view(1, 1, q_len, kv_len)
    out = F.scaled_dot_product_attention(q_b, k_b, v_b, attn_mask=mask, enable_gqa=True)
    return out.squeeze(0).transpose(0, 1)


@pytest.mark.parametrize("is_causal", [False, True])
def test_single_request_prefill_matches_dense(device, is_causal):
    cm, _ = _make(["r0"], device)
    seq_len = 40  # spans 3 pages at page_size=16
    q, k, v = _qkv(seq_len, device)

    cm.plan_attention(seq_lens=[seq_len], is_causal=is_causal, label="main")
    cm.plan_rope(seq_lens=[seq_len], label="main")
    got = cm.run_attention(q, k, v, layer_idx=0)

    want = _dense_reference(q, k, v, is_causal)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_ragged_batch_prefill_matches_per_request_dense(device):
    """Requests with different prefix lengths are packed into one call; each
    must attend only its own context."""
    cm, _ = _make(["r0", "r1", "r2"], device)
    seq_lens = [12, 37, 5]
    total = sum(seq_lens)
    q, k, v = _qkv(total, device, seed=1)

    cm.plan_attention(seq_lens=seq_lens, is_causal=False, label="main")
    cm.plan_rope(seq_lens=seq_lens, label="main")
    got = cm.run_attention(q, k, v, layer_idx=1)

    off = 0
    for sl in seq_lens:
        sub = slice(off, off + sl)
        want = _dense_reference(q[sub], k[sub], v[sub], is_causal=False)
        torch.testing.assert_close(got[sub], want, rtol=1e-4, atol=1e-4)
        off += sl


def test_suffix_attends_frozen_prefix(device):
    """The Pi0.5 action_gen pattern: prefill a prefix, then repeatedly attend
    it from a fixed-size suffix without advancing the cache.

    The suffix's own K/V is written into the cache each iteration, so the
    reference context is [prefix | suffix] — and because the same iteration
    runs twice with identical inputs, it must produce identical output (the
    prefix really is frozen).
    """
    cm, _ = _make(["r0"], device)
    prefix_len, suffix_len = 33, 10

    q_p, k_p, v_p = _qkv(prefix_len, device, seed=2)
    cm.plan_attention(seq_lens=[prefix_len], is_causal=False, label="main")
    cm.plan_rope(seq_lens=[prefix_len], label="main")
    cm.run_attention(q_p, k_p, v_p, layer_idx=0)
    cm.advance_seq_lens()

    q_s, k_s, v_s = _qkv(suffix_len, device, seed=3)
    outs = []
    for _ in range(2):
        cm.plan_attention(
            seq_lens=[suffix_len], is_causal=False, write_store=False, label="main",
        )
        cm.plan_rope(seq_lens=[suffix_len], label="main")
        outs.append(cm.run_attention(q_s, k_s, v_s, layer_idx=0))

    want = _dense_reference(
        q_s, torch.cat([k_p, k_s]), torch.cat([v_p, v_s]), is_causal=False,
    )
    torch.testing.assert_close(outs[0], want, rtol=1e-4, atol=1e-4)
    # Iteration 2 sees the same frozen prefix — bitwise-stable, not just close.
    torch.testing.assert_close(outs[1], outs[0], rtol=0, atol=0)


def test_kv_write_lands_in_paged_slots(device):
    """Read the cache back through the page table and compare to the source."""
    cm, kv_cache = _make(["r0", "r1"], device)
    seq_lens = [20, 9]
    total = sum(seq_lens)
    q, k, v = _qkv(total, device, seed=4)

    cm.plan_attention(seq_lens=seq_lens, is_causal=False, label="main")
    cm.plan_rope(seq_lens=seq_lens, label="main")
    cm.run_attention(q, k, v, layer_idx=1)

    off = 0
    for i, rid in enumerate(["r0", "r1"]):
        pages = cm.alloc_manager.get_state(rid, "main").page_indices
        idx = torch.tensor(pages, dtype=torch.long, device=device)
        flat = kv_cache[1][idx].transpose(0, 1).reshape(2, -1, NUM_KV_HEADS, HEAD_DIM)
        sub = slice(off, off + seq_lens[i])
        torch.testing.assert_close(flat[0, :seq_lens[i]], k[sub])
        torch.testing.assert_close(flat[1, :seq_lens[i]], v[sub])
        off += seq_lens[i]


def test_decode_step_causal_mask_is_bottom_right_anchored(device):
    """A 1-token append must see the ENTIRE prior context.

    SDPA's ``is_causal=True`` would anchor the mask top-left and let the new
    token see only position 0 — the bug this backend has to avoid.
    """
    cm, _ = _make(["r0"], device)
    prefix_len = 25

    q_p, k_p, v_p = _qkv(prefix_len, device, seed=5)
    cm.plan_attention(seq_lens=[prefix_len], is_causal=True, label="main")
    cm.plan_rope(seq_lens=[prefix_len], label="main")
    cm.run_attention(q_p, k_p, v_p, layer_idx=0)
    cm.advance_seq_lens()

    q_d, k_d, v_d = _qkv(1, device, seed=6)
    cm.plan_attention(seq_lens=[1], is_causal=True, label="main")
    cm.plan_rope(seq_lens=[1], label="main")
    got = cm.run_attention(q_d, k_d, v_d, layer_idx=0)

    want = _dense_reference(
        q_d, torch.cat([k_p, k_d]), torch.cat([v_p, v_d]), is_causal=True,
    )
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_bfloat16_cache_roundtrip(device):
    """Serving runs a bf16 cache; the plan must adopt the cache dtype rather
    than the query dtype, or the paged write raises on a dtype mismatch."""
    cm, kv_cache = _make(["r0"], device, dtype=torch.bfloat16)
    seq_len = 18
    q, k, v = _qkv(seq_len, device, dtype=torch.float32, seed=7)

    cm.plan_attention(seq_lens=[seq_len], is_causal=False, label="main")
    cm.plan_rope(seq_lens=[seq_len], label="main")
    got = cm.run_attention(q, k, v, layer_idx=0)

    assert got.dtype == torch.float32  # returned in the query's dtype
    want = _dense_reference(
        q.bfloat16(), k.bfloat16(), v.bfloat16(), is_causal=False,
    ).float()
    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2)
