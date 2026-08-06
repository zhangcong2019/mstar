"""``mstar.utils.rope_torch.apply_rope_pos_ids`` — the non-CUDA RoPE.

Two things are checked:
  1. It matches an independent, deliberately naive reference implementation
     (so a refactor of the vectorized version can't silently drift).
  2. On a CUDA box, it matches ``flashinfer.rope.apply_rope_pos_ids_inplace``
     bit-for-bit-ish — that is the semantics being replicated, and the whole
     point is that a model produces the same numbers on either device.
"""

import math

import pytest
import torch

from mstar.utils.rope_torch import apply_rope_pos_ids

HEAD_DIM = 64
NUM_QO_HEADS = 8
NUM_KV_HEADS = 2
NNZ = 17


def _reference(x, pos_ids, rotary_dim, interleave, rope_scale, rope_theta):
    """Naive per-(token, head, pair) rotation. Slow and obviously correct."""
    out = x.clone().to(torch.float64)
    half = rotary_dim // 2
    for t in range(x.shape[0]):
        pos = float(pos_ids[t]) / rope_scale
        for h in range(x.shape[1]):
            for i in range(half):
                angle = pos * (rope_theta ** (-2.0 * i / rotary_dim))
                if interleave:
                    a, b = 2 * i, 2 * i + 1
                else:
                    a, b = i, i + half
                x0 = float(x[t, h, a])
                x1 = float(x[t, h, b])
                out[t, h, a] = x0 * math.cos(angle) - x1 * math.sin(angle)
                out[t, h, b] = x0 * math.sin(angle) + x1 * math.cos(angle)
    return out.to(x.dtype)


def _inputs(dtype=torch.float32):
    gen = torch.Generator().manual_seed(0)
    q = torch.randn(NNZ, NUM_QO_HEADS, HEAD_DIM, generator=gen, dtype=dtype)
    k = torch.randn(NNZ, NUM_KV_HEADS, HEAD_DIM, generator=gen, dtype=dtype)
    pos_ids = torch.arange(NNZ, dtype=torch.long) * 3 + 5
    return q, k, pos_ids


@pytest.mark.parametrize("interleave", [False, True])
@pytest.mark.parametrize("rotary_dim", [HEAD_DIM, HEAD_DIM // 2])
@pytest.mark.parametrize("rope_scale", [1.0, 4.0])
def test_matches_naive_reference(interleave, rotary_dim, rope_scale):
    q, k, pos_ids = _inputs()
    rope_theta = 10000.0

    q_out, k_out = apply_rope_pos_ids(
        q, k, pos_ids,
        rotary_dim=rotary_dim, interleave=interleave,
        rope_scale=rope_scale, rope_theta=rope_theta,
    )

    for got, src in ((q_out, q), (k_out, k)):
        want = _reference(src, pos_ids, rotary_dim, interleave, rope_scale, rope_theta)
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_tail_channels_pass_through_untouched():
    """Channels beyond ``rotary_dim`` must be copied, not rotated."""
    q, k, pos_ids = _inputs()
    rotary_dim = HEAD_DIM // 2
    q_out, k_out = apply_rope_pos_ids(q, k, pos_ids, rotary_dim=rotary_dim)
    torch.testing.assert_close(q_out[..., rotary_dim:], q[..., rotary_dim:])
    torch.testing.assert_close(k_out[..., rotary_dim:], k[..., rotary_dim:])


def test_position_zero_is_identity():
    q, k, _ = _inputs()
    pos_ids = torch.zeros(NNZ, dtype=torch.long)
    q_out, k_out = apply_rope_pos_ids(q, k, pos_ids)
    torch.testing.assert_close(q_out, q)
    torch.testing.assert_close(k_out, k)


def test_odd_rotary_dim_rejected():
    q, k, pos_ids = _inputs()
    with pytest.raises(ValueError, match="even"):
        apply_rope_pos_ids(q, k, pos_ids, rotary_dim=7)


def test_rotary_dim_larger_than_head_dim_rejected():
    q, k, pos_ids = _inputs()
    with pytest.raises(ValueError, match="exceeds head_dim"):
        apply_rope_pos_ids(q, k, pos_ids, rotary_dim=HEAD_DIM * 2)


@pytest.mark.parametrize("interleave", [False, True])
def test_matches_flashinfer(interleave):
    """The CUDA kernel is the behaviour being replicated — compare directly."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    flashinfer = pytest.importorskip("flashinfer")

    q, k, pos_ids = _inputs(dtype=torch.bfloat16)
    q, k, pos_ids = q.cuda(), k.cuda(), pos_ids.cuda()

    q_fi, k_fi = q.clone(), k.clone()
    flashinfer.rope.apply_rope_pos_ids_inplace(
        q_fi, k_fi, pos_ids,
        rotary_dim=HEAD_DIM, interleave=interleave,
        rope_scale=1.0, rope_theta=10000.0,
    )

    q_out, k_out = apply_rope_pos_ids(
        q, k, pos_ids, rotary_dim=HEAD_DIM, interleave=interleave,
    )
    torch.testing.assert_close(q_out, q_fi, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k_out, k_fi, rtol=2e-2, atol=2e-2)


# ── Llama-3.1 frequency correction ──────────────────────────────────────────
#
# ``ParallelAttention._apply_rope`` passes low_freq_factor / high_freq_factor /
# old_context_len unconditionally, so EVERY model routes through this variant
# — including Gemma-based ones like Pi0.5, which rely on the defaults making it
# a no-op.

@pytest.mark.parametrize("interleave", [False, True])
def test_llama31_defaults_equal_plain_rope(interleave):
    """low_freq_factor == high_freq_factor == 1.0 and rope_scale == 1.0 is the
    identity correction — it must give exactly plain RoPE."""
    from mstar.utils.rope_torch import apply_llama31_rope_pos_ids

    q, k, pos_ids = _inputs()
    plain = apply_rope_pos_ids(q, k, pos_ids, interleave=interleave)
    llama = apply_llama31_rope_pos_ids(q, k, pos_ids, interleave=interleave)
    torch.testing.assert_close(llama[0], plain[0], rtol=0, atol=0)
    torch.testing.assert_close(llama[1], plain[1], rtol=0, atol=0)


def test_llama31_defaults_produce_no_nan_despite_zero_band_width():
    """``high_freq_factor - low_freq_factor`` is 0 at the defaults; the
    interpolation term must not leak a NaN into the result."""
    from mstar.utils.rope_torch import apply_llama31_rope_pos_ids

    q, k, pos_ids = _inputs()
    q_out, k_out = apply_llama31_rope_pos_ids(
        q, k, pos_ids, rope_scale=8.0,
        low_freq_factor=1.0, high_freq_factor=1.0, old_context_len=8192,
    )
    assert torch.isfinite(q_out).all()
    assert torch.isfinite(k_out).all()


def test_llama31_scaling_stretches_long_wavelengths():
    """With a real Llama-3.1 config, low-frequency (long-wavelength) channels
    get their frequency divided by rope_scale while high-frequency ones don't.
    Compare against the correction applied by hand."""
    from mstar.utils.rope_torch import _inv_freq, apply_llama31_rope_pos_ids

    q, k, pos_ids = _inputs()
    rope_scale, rope_theta = 8.0, 500000.0
    low_ff, high_ff, old_ctx = 1.0, 4.0, 8192

    q_out, _ = apply_llama31_rope_pos_ids(
        q, k, pos_ids, rope_theta=rope_theta, rope_scale=rope_scale,
        low_freq_factor=low_ff, high_freq_factor=high_ff, old_context_len=old_ctx,
    )

    inv = _inv_freq(HEAD_DIM, rope_theta, q.device)
    wavelen = 2.0 * torch.pi / inv
    scaled = torch.where(wavelen > old_ctx / low_ff, inv / rope_scale, inv)
    smooth = (old_ctx / wavelen - low_ff) / (high_ff - low_ff)
    smoothed = (1 - smooth) * scaled / rope_scale + smooth * scaled
    medium = (wavelen >= old_ctx / high_ff) & (wavelen <= old_ctx / low_ff)
    want_inv = torch.where(medium, smoothed, scaled)

    angles = pos_ids.float().unsqueeze(-1) * want_inv
    cos, sin = torch.cos(angles).unsqueeze(1), torch.sin(angles).unsqueeze(1)
    half = HEAD_DIM // 2
    first, second = q[..., :half], q[..., half:]
    want = torch.cat((first * cos - second * sin, first * sin + second * cos), -1)

    torch.testing.assert_close(q_out, want, rtol=1e-5, atol=1e-5)
    # Sanity: the correction is not a no-op at these settings.
    assert not torch.allclose(q_out, apply_rope_pos_ids(
        q, k, pos_ids, rope_theta=rope_theta, rope_scale=rope_scale,
    )[0])


@pytest.mark.parametrize("interleave", [False, True])
def test_llama31_matches_flashinfer(interleave):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    flashinfer = pytest.importorskip("flashinfer")
    from mstar.utils.rope_torch import apply_llama31_rope_pos_ids

    q, k, pos_ids = _inputs(dtype=torch.bfloat16)
    q, k, pos_ids = q.cuda(), k.cuda(), pos_ids.cuda()
    kwargs = dict(
        rotary_dim=HEAD_DIM, interleave=interleave, rope_scale=8.0,
        rope_theta=500000.0, low_freq_factor=1.0, high_freq_factor=4.0,
        old_context_len=8192,
    )

    q_fi, k_fi = q.clone(), k.clone()
    flashinfer.rope.apply_llama31_rope_pos_ids_inplace(q_fi, k_fi, pos_ids, **kwargs)

    q_out, k_out = apply_llama31_rope_pos_ids(q, k, pos_ids, **kwargs)
    torch.testing.assert_close(q_out, q_fi, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(k_out, k_fi, rtol=2e-2, atol=2e-2)
