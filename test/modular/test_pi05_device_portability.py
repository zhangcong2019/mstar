"""Pi0.5 pieces that used to assume CUDA.

Each test pins one specific assumption that broke on Intel XPU:
  * the sincos timestep basis was built as a float64 device tensor — consumer
    Intel GPUs report ``has_fp64=0`` and raise on any fp64 kernel;
  * ``normalize_float_images`` gated its sync-free path on ``is_cuda``, so XPU
    tensors fell through to a blocking ``float(images.min())``;
  * the CUDA-graph configs were emitted unconditionally.
"""

import pytest
import torch

from mstar.model.pi05.components.flow_matching import (
    sincos_timestep_embedding,
    timestep_omega,
)
from mstar.model.pi05.kernels.image_normalize import normalize_float_images

HAS_XPU = hasattr(torch, "xpu") and torch.xpu.is_available()


def _devices():
    return ["cpu"] + (["xpu"] if HAS_XPU else [])


@pytest.fixture(params=_devices())
def device(request):
    return torch.device(request.param)


# ── timestep basis ──────────────────────────────────────────────────────────

def test_timestep_omega_never_lands_on_device_as_fp64(device):
    omega = timestep_omega(1024, device=device)
    assert omega.dtype == torch.float32
    assert omega.device.type == device.type
    assert omega.shape == (512,)


def test_timestep_omega_keeps_fp64_precision():
    """The geometric progression is the reason for fp64 — computing it in
    float32 loses the high-frequency components. Check we kept the fp64
    result, just stored as float32."""
    min_period, max_period, dim = 4e-3, 4.0, 1024
    got = timestep_omega(dim, min_period, max_period).double()

    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float64)
    want = 2.0 * torch.pi / (min_period * (max_period / min_period) ** fraction)

    # float32 storage bounds the error at ~1e-7 relative; a float32-computed
    # progression drifts far more than that on the fast end.
    torch.testing.assert_close(got, want, rtol=1e-6, atol=0)


def test_sincos_embedding_matches_openpi_formula(device):
    dim = 64
    omega = timestep_omega(dim, device=device)
    t = torch.tensor([0.0, 0.3, 1.0], device=device)

    emb = sincos_timestep_embedding(t, dim=dim, omega=omega)

    assert emb.shape == (3, dim)
    angles = t.unsqueeze(-1) * omega
    torch.testing.assert_close(emb[:, : dim // 2], torch.sin(angles))
    torch.testing.assert_close(emb[:, dim // 2 :], torch.cos(angles))


def test_sincos_embedding_builds_its_own_omega_and_buffer(device):
    """Both are optional — the hot path passes cached ones, callers that don't
    care (tests, one-off comparisons) should not have to construct them."""
    t = torch.tensor([0.25], device=device)
    emb = sincos_timestep_embedding(t, dim=32)
    assert emb.shape == (1, 32)
    assert emb.device.type == device.type


def test_sincos_embedding_fills_supplied_buffer_in_place(device):
    dim = 32
    buf = torch.empty(2, dim, device=device)
    t = torch.tensor([0.1, 0.9], device=device)
    out = sincos_timestep_embedding(t, dim=dim, output_buffer=buf)
    assert out.data_ptr() == buf.data_ptr()


def test_sincos_embedding_rejects_odd_dim():
    with pytest.raises(ValueError, match="even dim"):
        sincos_timestep_embedding(torch.tensor([0.5]), dim=7)


# ── image normalization ─────────────────────────────────────────────────────

@pytest.mark.parametrize("in_range", ["unit", "signed"])
def test_normalize_float_images_detects_range(device, in_range):
    gen = torch.Generator().manual_seed(0)
    base = torch.rand(2, 3, 8, 8, generator=gen)          # [0, 1]
    images = base if in_range == "unit" else base * 2 - 1  # [-1, 1]
    want = base * 2 - 1                                    # both map to [-1, 1]

    got = normalize_float_images(images.to(device))

    assert got.device.type == device.type
    assert got.shape == images.shape
    torch.testing.assert_close(got.cpu(), want, rtol=1e-5, atol=1e-5)


def test_normalize_float_images_is_sync_free_on_accelerators(device, monkeypatch):
    """The accelerator path must keep the range predicate on-device. Poison
    ``Tensor.item`` — anything that forces the value to the host trips it."""
    if device.type == "cpu":
        pytest.skip("CPU path deliberately uses the plain host branch")

    def _boom(self, *a, **kw):
        raise AssertionError("host sync in normalize_float_images")

    monkeypatch.setattr(torch.Tensor, "item", _boom)
    out = normalize_float_images(torch.rand(1, 3, 4, 4, device=device))
    assert out.device.type == device.type


def test_normalize_float_images_empty_passthrough(device):
    empty = torch.empty(0, device=device)
    assert normalize_float_images(empty).numel() == 0


# ── CUDA-graph gating ───────────────────────────────────────────────────────

def test_cuda_graph_configs_empty_off_cuda():
    from mstar.model.pi05.config import Pi05Config
    from mstar.model.pi05.submodules import Pi05LLMSubmodule, Pi05ViTEncoderSubmodule

    cfg = Pi05Config()
    dev = torch.device("xpu:0" if HAS_XPU else "cpu")

    # __init__ is bypassed: these two methods read only self.config, and
    # building the real submodules would pull in the full weight stack.
    vit = object.__new__(Pi05ViTEncoderSubmodule)
    vit.config = cfg
    llm = object.__new__(Pi05LLMSubmodule)
    llm.config = cfg

    assert vit.get_cuda_graph_configs(dev) == []
    assert llm.get_cuda_graph_configs(dev) == []
