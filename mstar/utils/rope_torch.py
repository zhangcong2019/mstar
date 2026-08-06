"""Pure-PyTorch RoPE, semantically identical to ``flashinfer.rope``.

Used on devices where FlashInfer isn't available (Intel XPU, CPU). The
reference being matched is
``flashinfer.rope.apply_rope_pos_ids_inplace(q, k, pos_ids, rotary_dim,
interleave, rope_scale, rope_theta)``:

  * ``pos_ids`` is one position per *token* (shape ``[nnz]``), broadcast
    across heads. q/k are ``[nnz, num_heads, head_dim]``.
  * Only the leading ``rotary_dim`` channels are rotated; the tail passes
    through untouched.
  * ``inv_freq[i] = rope_theta ** (-2i / rotary_dim)`` and positions are
    divided by ``rope_scale`` (linear position scaling).
  * ``interleave=False`` is the "neox" layout — the rotary slice is split in
    half and the halves are paired. ``interleave=True`` is the "gptj" layout
    — adjacent even/odd channels are paired.

Rotation is computed in float32 regardless of input dtype (bf16 has ~3
decimal digits, and the position-dependent angles are exactly where that
hurts), then cast back.
"""

from __future__ import annotations

import torch


def _inv_freq(
    rotary_dim: int, rope_theta: float, device
) -> torch.Tensor:
    """``rope_theta ** (-2i / rotary_dim)`` for ``i`` in ``[0, rotary_dim/2)``."""
    exponent = torch.arange(
        0, rotary_dim, 2, dtype=torch.float32, device=device
    ) / rotary_dim
    return torch.pow(
        torch.tensor(rope_theta, dtype=torch.float32, device=device), -exponent
    )


def _angles_to_cos_sin(angles: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.cos(angles), torch.sin(angles)


def _rotary_freqs(
    pos_ids: torch.Tensor,
    rotary_dim: int,
    rope_scale: float,
    rope_theta: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin) of shape ``[nnz, rotary_dim // 2]``, float32."""
    inv_freq = _inv_freq(rotary_dim, rope_theta, pos_ids.device)
    angles = pos_ids.to(torch.float32).div(rope_scale).unsqueeze(-1) * inv_freq
    assert angles.shape[-1] == rotary_dim // 2
    return _angles_to_cos_sin(angles)


def _llama31_rotary_freqs(
    pos_ids: torch.Tensor,
    rotary_dim: int,
    rope_scale: float,
    rope_theta: float,
    low_freq_factor: float,
    high_freq_factor: float,
    old_context_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(cos, sin) with the Llama-3.1 wavelength-dependent frequency correction.

    Mirrors ``flashinfer.rope.apply_llama31_rope_pos_ids_inplace`` / Meta's
    reference: long-wavelength (low-frequency) components are divided by
    ``rope_scale``, short-wavelength ones are left alone, and the band in
    between is linearly interpolated. Positions are NOT divided by
    ``rope_scale`` here — the scaling is folded into the frequencies instead.
    """
    inv_freq = _inv_freq(rotary_dim, rope_theta, pos_ids.device)
    wavelen = 2.0 * torch.pi / inv_freq

    low_wavelen = old_context_len / low_freq_factor
    high_wavelen = old_context_len / high_freq_factor

    scaled = torch.where(wavelen > low_wavelen, inv_freq / rope_scale, inv_freq)

    # Interpolation band. When low_freq_factor == high_freq_factor (the
    # component defaults, i.e. "no Llama-3.1 scaling") the denominator is 0
    # and the band is empty; clamp so the unselected branch can't produce a
    # NaN that torch.where would propagate on some backends.
    denom = high_freq_factor - low_freq_factor
    smooth = (old_context_len / wavelen - low_freq_factor) / (
        denom if denom != 0 else 1.0
    )
    smoothed = (1.0 - smooth) * scaled / rope_scale + smooth * scaled
    is_medium = (wavelen >= high_wavelen) & (wavelen <= low_wavelen) & (denom != 0)
    inv_freq = torch.where(is_medium, smoothed, scaled)

    angles = pos_ids.to(torch.float32).unsqueeze(-1) * inv_freq
    return _angles_to_cos_sin(angles)


def _rotate(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rotary_dim: int,
    interleave: bool,
) -> torch.Tensor:
    """Apply the rotation to ``x`` of shape ``[nnz, num_heads, head_dim]``.

    ``cos``/``sin`` are ``[nnz, rotary_dim // 2]``; they gain a head axis here
    so one set of angles serves every head.
    """
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    rot, passthrough = x_f32[..., :rotary_dim], x_f32[..., rotary_dim:]

    # [nnz, 1, rotary_dim // 2] -> broadcasts over heads.
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    if interleave:
        first, second = rot[..., 0::2], rot[..., 1::2]
    else:
        half = rotary_dim // 2
        first, second = rot[..., :half], rot[..., half:]

    out_first = first * cos - second * sin
    out_second = first * sin + second * cos

    if interleave:
        # Re-weave even/odd channels back into place.
        out_rot = torch.stack((out_first, out_second), dim=-1).flatten(-2)
    else:
        out_rot = torch.cat((out_first, out_second), dim=-1)

    if passthrough.shape[-1]:
        out_rot = torch.cat((out_rot, passthrough), dim=-1)
    return out_rot.to(orig_dtype)


def apply_rope_pos_ids(
    q: torch.Tensor,
    k: torch.Tensor,
    pos_ids: torch.Tensor,
    rotary_dim: int | None = None,
    interleave: bool = False,
    rope_scale: float = 1.0,
    rope_theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE ``q`` and ``k`` at ``pos_ids``; returns new tensors.

    Args:
        q: ``[nnz, num_qo_heads, head_dim]``
        k: ``[nnz, num_kv_heads, head_dim]``
        pos_ids: ``[nnz]`` integer positions, one per token.
        rotary_dim: channels to rotate; defaults to the full ``head_dim``.

    Returns:
        ``(q_rotated, k_rotated)`` with the input shapes and dtypes.
    """
    head_dim = q.shape[-1]
    rd = head_dim if rotary_dim is None else rotary_dim
    if rd % 2 != 0:
        raise ValueError(f"rotary_dim must be even, got {rd}")
    if rd > head_dim:
        raise ValueError(f"rotary_dim {rd} exceeds head_dim {head_dim}")

    cos, sin = _rotary_freqs(pos_ids, rd, rope_scale, rope_theta)
    return (
        _rotate(q, cos, sin, rd, interleave),
        _rotate(k, cos, sin, rd, interleave),
    )


def apply_llama31_rope_pos_ids(
    q: torch.Tensor,
    k: torch.Tensor,
    pos_ids: torch.Tensor,
    rotary_dim: int | None = None,
    interleave: bool = False,
    rope_scale: float = 1.0,
    rope_theta: float = 10000.0,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 1.0,
    old_context_len: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`apply_rope_pos_ids` with the Llama-3.1 frequency correction.

    ``ParallelAttention._apply_rope`` always routes here — it passes the three
    Llama-3.1 knobs unconditionally, defaulting to
    ``low_freq_factor == high_freq_factor == 1.0``, which makes the correction
    the identity. Models that actually use Llama-3.1 scaling override them.
    """
    head_dim = q.shape[-1]
    rd = head_dim if rotary_dim is None else rotary_dim
    if rd % 2 != 0:
        raise ValueError(f"rotary_dim must be even, got {rd}")
    if rd > head_dim:
        raise ValueError(f"rotary_dim {rd} exceeds head_dim {head_dim}")

    cos, sin = _llama31_rotary_freqs(
        pos_ids, rd, rope_scale, rope_theta,
        low_freq_factor, high_freq_factor, old_context_len,
    )
    return (
        _rotate(q, cos, sin, rd, interleave),
        _rotate(k, cos, sin, rd, interleave),
    )
