"""Flow-matching utilities for Pi0.5: timestep embedding, Euler step, state discretization."""


import torch


def timestep_omega(
    dim: int,
    min_period: float = 4e-3,
    max_period: float = 4.0,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Angular frequencies for :func:`sincos_timestep_embedding`, shape ``(dim // 2,)``.

    The geometric progression between ``min_period`` and ``max_period`` is
    evaluated in **float64 on the CPU** and only then cast to ``dtype`` and
    moved to ``device``. Two reasons:

      * Precision — this matches the openpi reference. float32 rounds the
        higher-frequency components, and that error compounds through
        time_mlp -> adaRMS -> 18 layers.
      * Portability — consumer Intel GPUs report ``has_fp64=0`` and raise on
        any float64 kernel, so the fp64 arithmetic cannot happen on device.

    Called once and cached by the caller; the result is a small constant.
    """
    if dim % 2 != 0:
        raise ValueError(f"sincos embedding requires even dim, got {dim}")
    fraction = torch.linspace(0.0, 1.0, dim // 2, dtype=torch.float64)
    period = min_period * torch.pow(
        torch.tensor(max_period / min_period, dtype=torch.float64), fraction
    )
    return (2.0 * torch.pi / period).to(dtype=dtype, device=device)


def sincos_timestep_embedding(
    t: torch.Tensor,
    dim: int,
    omega: torch.Tensor | None = None,
    output_buffer: torch.Tensor | None = None,
    min_period: float = 4e-3,
    max_period: float = 4.0,
) -> torch.Tensor:
    """Sinusoidal timestep embedding (matches the openpi reference).

    Args:
        t: scalar or 1D tensor of timesteps in [0, 1].
        dim: embedding dimension. Must be even.
        omega: precomputed angular frequencies of shape ``(dim // 2,)`` from
            :func:`timestep_omega`. Built on the fly when omitted — the hot
            path passes a cached one.
        output_buffer: ``(N, dim)`` destination, filled in place to avoid a
            per-step allocation. Allocated here when omitted.
        min_period / max_period: frequency range for the sinusoidal basis.
            Ignored when ``omega`` is supplied.

    Returns:
        Tensor of shape ``(*t.shape, dim)`` with the sin/cos embedding.
    """
    if dim % 2 != 0:
        raise ValueError(f"sincos embedding requires even dim, got {dim}")
    if t.dim() == 0:
        t = t[None]

    if omega is None:
        omega = timestep_omega(
            dim, min_period, max_period, device=t.device, dtype=t.dtype,
        )
    omega = omega.to(t.dtype)

    if output_buffer is None:
        output_buffer = torch.empty(
            t.shape[0], dim, device=t.device, dtype=t.dtype,
        )

    K = dim // 2
    # angles: (N, K)
    angles = t.unsqueeze(-1) * omega  # omega should be (K,)

    # Fill in-place instead of cat
    output_buffer[:, :K] = torch.sin(angles)
    output_buffer[:, K:] = torch.cos(angles)

    return output_buffer


def euler_step(
    x: torch.Tensor,
    velocity: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """One Euler integration step: x_{t+dt} = x_t + dt * v(x_t, t)."""
    return x + dt * velocity


def discretize_state(
    state: torch.Tensor,
    num_bins: int = 256,
    value_min: float = -1.0,
    value_max: float = 1.0,
) -> torch.Tensor:
    """Map continuous robot state values in [value_min, value_max] to bin indices.

    Used by Pi0.5 to tokenize proprioceptive state into language tokens that
    PaliGemma can embed alongside image and language tokens.

    Args:
        state: 1D tensor of state values.
        num_bins: number of discrete bins.
        value_min / value_max: assumed range of normalized state values.

    Returns:
        1D ``torch.long`` tensor of bin indices in ``[0, num_bins)``.
    """
    clamped = state.clamp(value_min, value_max)
    normalized = (clamped - value_min) / (value_max - value_min)
    indices = (normalized * (num_bins - 1)).round().to(torch.long)
    return indices.clamp(0, num_bins - 1)
