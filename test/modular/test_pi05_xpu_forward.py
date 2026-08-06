"""Pi0.5's two graph walks, end-to-end on the SDPA backend.

This is the integration counterpart to the unit tests: it wires the *real*
``Pi05PaliGemmaExpert`` / ``Pi05ActionExpert`` (hence ``ParallelAttention`` ->
``cache_handle.apply_rope`` -> ``cache_handle.run_attention``, Gemma
``RMSNorm``, and ``AdaRMSNorm``'s eager adaRMS fallback) to a real paged KV
cache and runs prefill followed by the full flow-matching loop.

Random weights and a deliberately small config — the question here is "does
the whole stack execute and stay finite off CUDA", not "are the numbers right"
(the reference-equivalence tests own that, and they need the real checkpoint).
Numerics are pinned by comparing XPU against CPU on identical inputs.
"""

import pytest
import torch

from mstar.communication.tensors import LocalTransferEngine
from mstar.engine.cache_manager import WorkspaceBufferManager, create_cache_manager
from mstar.engine.kv_store import KVCacheConfig, PagedAllocationManager, TransferEngineInfo
from mstar.model.pi05.components.action_expert import Pi05ActionExpert, Pi05TimeMLP
from mstar.model.pi05.components.flow_matching import (
    sincos_timestep_embedding,
    timestep_omega,
)
from mstar.model.pi05.components.paligemma import Pi05PaliGemmaExpert
from mstar.model.pi05.config import Pi05Config

HAS_XPU = hasattr(torch, "xpu") and torch.xpu.is_available()

# Pi0.5's real head geometry (so GQA and the shared prefix/action KV dims are
# exercised) with a shallow stack and narrow MLPs to keep the test quick.
CONFIG = Pi05Config(
    num_layers=2,
    num_qo_heads=8,
    num_kv_heads=1,
    head_dim=64,
    hidden_size=128,
    pali_intermediate_size=256,
    action_hidden_size=64,
    action_intermediate_size=128,
    num_flow_steps=10,
    action_horizon=12,
    action_dim=32,
)
PREFIX_LEN = 37


def _build(device):
    torch.manual_seed(0)
    paligemma = Pi05PaliGemmaExpert(CONFIG).to(device).float()
    action_expert = Pi05ActionExpert(CONFIG).to(device).float()
    time_mlp = Pi05TimeMLP(CONFIG.action_hidden_size).to(device).float()
    action_in = torch.nn.Linear(CONFIG.action_dim, CONFIG.action_hidden_size).to(device).float()
    action_out = torch.nn.Linear(CONFIG.action_hidden_size, CONFIG.action_dim).to(device).float()

    # mstar's parallel linears allocate with torch.empty and expect the weight
    # loader to fill them, and AdaRMSNorm zero-inits its projection (making
    # every conditional norm the identity, which would hide any adaRMS bug).
    # Give every parameter a real value.
    gen = torch.Generator(device="cpu").manual_seed(7)
    for mod in (paligemma, action_expert, time_mlp, action_in, action_out):
        for name, param in mod.named_parameters():
            init = torch.randn(
                param.shape, generator=gen, dtype=torch.float32
            ) * (0.0 if name.endswith("bias") else 0.02)
            param.data.copy_(init.to(param.device))
    # Gemma RMSNorm stores (weight - 1), so it must stay centred on zero;
    # the loop above already left it small, which is the right regime.
    return paligemma, action_expert, time_mlp, action_in, action_out


def _cache(device):
    cfg = KVCacheConfig(
        num_layers=CONFIG.num_layers,
        num_kv_heads=CONFIG.num_kv_heads,
        num_qo_heads=CONFIG.num_qo_heads,
        head_dim=CONFIG.head_dim,
        max_seq_len=256,
        max_num_pages=64,
        page_size=16,
        attention_backend="xpu_sdpa",
    )
    kv_cache = torch.zeros(
        cfg.num_layers, cfg.max_num_pages, 2, cfg.page_size,
        cfg.num_kv_heads, cfg.head_dim,
        dtype=torch.float32, device=device,
    )
    alloc = PagedAllocationManager(
        cfg, kv_cache, TransferEngineInfo("h", "h", LocalTransferEngine("h"))
    )
    alloc.add_request("r0", ["main"])
    return create_cache_manager(
        request_ids=["r0"],
        active_labels_per_request={"r0": "main"},
        kv_cache=kv_cache,
        alloc_manager=alloc,
        buffer_manager=WorkspaceBufferManager(1024, device),
        kv_cache_config=cfg,
        device=device,
        auto_write_store=False,
    )


@torch.no_grad()
def _run(device):
    """Prefill the prefix, then run the full Euler loop. Returns the actions."""
    device = torch.device(device)
    paligemma, action_expert, time_mlp, action_in, action_out = _build(device)
    cm = _cache(device)

    gen = torch.Generator().manual_seed(1)
    prefix = torch.randn(
        PREFIX_LEN, CONFIG.hidden_size, generator=gen, dtype=torch.float32
    ).to(device)
    actions = torch.randn(
        CONFIG.action_horizon, CONFIG.action_dim, generator=gen, dtype=torch.float32
    ).to(device)

    # ── prefill: bidirectional over the prefix, writes the KV cache ──
    cm.set_active_label("main")
    cm.plan_attention(seq_lens=[PREFIX_LEN], is_causal=False, label="main")
    cm.plan_rope(seq_lens=[PREFIX_LEN], label="main")
    paligemma(query_sequence=prefix, cache_handle=cm, write_cache=True)

    # ── action_gen: N Euler steps over the frozen prefix ──
    omega = timestep_omega(CONFIG.action_hidden_size, device=device)
    horizon = CONFIG.action_horizon
    for step in range(CONFIG.num_flow_steps):
        cm.plan_attention(
            seq_lens=[horizon], is_causal=False, write_store=False, label="main",
        )
        cm.plan_rope(seq_lens=[horizon], label="main")

        t = torch.tensor([1.0 - step / CONFIG.num_flow_steps], device=device)
        time_emb = sincos_timestep_embedding(
            t, dim=CONFIG.action_hidden_size, omega=omega,
        )
        suffix_out = action_expert(
            query_sequence=action_in(actions),
            cache_handle=cm,
            adarms_cond=time_mlp(time_emb),
        )
        actions = actions + (-1.0 / CONFIG.num_flow_steps) * action_out(suffix_out)

    return actions


@torch.no_grad()
def test_full_walk_runs_and_stays_finite():
    actions = _run("cpu")
    assert actions.shape == (CONFIG.action_horizon, CONFIG.action_dim)
    assert torch.isfinite(actions).all()
    # The Euler loop must actually move the latents — an identity action
    # expert (e.g. adaRMS silently zeroed) would leave them untouched.
    assert actions.abs().sum() > 0


@pytest.mark.skipif(not HAS_XPU, reason="needs Intel XPU")
@torch.no_grad()
def test_xpu_matches_cpu():
    """Same weights, same inputs, different device — the SDPA backend, the
    torch RoPE, and the eager adaRMS must all agree with the CPU run."""
    torch.testing.assert_close(
        _run("xpu").cpu(), _run("cpu"), rtol=2e-4, atol=2e-4,
    )
