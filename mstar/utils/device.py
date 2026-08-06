"""Accelerator-agnostic device helpers.

mstar was written against CUDA and spells that assumption in a handful of
ways: ``torch.cuda.set_device``, ``torch.amp.autocast("cuda", ...)``,
``safe_open(device="cuda")``, ``f"cuda:{rank}"``. Intel XPU (``torch.xpu``)
mirrors the ``torch.cuda`` API closely enough that a thin indirection layer
covers almost all of it.

Everything here takes a ``torch.device`` or a device string and is safe to
call on a machine with neither CUDA nor XPU present.
"""

from __future__ import annotations

import torch

# Accelerator backends we know how to drive, in preference order. Each name
# must be an attribute of ``torch`` exposing the ``torch.cuda``-style API
# (``is_available``, ``set_device``, ``Stream``, ``Event``, ``synchronize``).
_ACCELERATORS = ("cuda", "xpu")


def as_device(device) -> torch.device:
    """Coerce a device string / index / ``torch.device`` to ``torch.device``."""
    if isinstance(device, torch.device):
        return device
    return torch.device(device)


def device_module(device):
    """Return the ``torch.cuda``-like module for ``device``, or None.

    ``device_module("xpu:0")`` -> ``torch.xpu``. Returns None for CPU/meta and
    for accelerators this build of torch doesn't expose, so callers can write
    ``mod = device_module(d); if mod is not None: mod.set_device(d)``.
    """
    dev_type = as_device(device).type
    if dev_type not in _ACCELERATORS:
        return None
    return getattr(torch, dev_type, None)


def is_accelerator(device) -> bool:
    """True when ``device`` names a GPU-like backend we support."""
    return as_device(device).type in _ACCELERATORS


def accelerator_available() -> bool:
    """True when any supported accelerator is usable in this process."""
    return any(
        getattr(torch, name, None) is not None
        and getattr(torch, name).is_available()
        for name in _ACCELERATORS
    )


def default_accelerator_type() -> str:
    """The device type to use when the caller didn't say — ``"cpu"`` if none."""
    for name in _ACCELERATORS:
        mod = getattr(torch, name, None)
        if mod is not None and mod.is_available():
            return name
    return "cpu"


def autocast_device_type(device) -> str:
    """The ``device_type`` string ``torch.amp.autocast`` expects.

    Passing ``"cuda"`` while the tensors live on XPU doesn't raise — autocast
    simply never fires, so a bf16 policy silently degrades to fp32. Always
    derive this from the real device.

    ``None`` (an engine whose device isn't bound yet) resolves to whatever
    accelerator this process has.
    """
    if device is None:
        return default_accelerator_type()
    dev_type = as_device(device).type
    return dev_type if dev_type in _ACCELERATORS else "cpu"


def supports_cuda_graphs(device) -> bool:
    """True only for real CUDA devices.

    Graph capture (``torch.cuda.graphs``) has no XPU equivalent here, so
    submodules gate ``get_cuda_graph_configs`` on this and the engines skip
    capture entirely.
    """
    return as_device(device).type == "cuda" and torch.cuda.is_available()


def safetensors_device(device) -> str:
    """Device string accepted by ``safetensors.safe_open``.

    safetensors takes ``"cpu"`` or ``"cuda"`` (no index) — not ``"cuda:0"``
    and not ``"xpu"``. Callers already re-``.to(device)`` when this differs
    from the target device, so mapping unknown accelerators to ``"cpu"`` is
    a correct (host-staged) load rather than a failure.
    """
    dev_type = as_device(device).type
    return "cuda" if dev_type == "cuda" else "cpu"


def supports_float64(device) -> bool:
    """True when ``device`` can execute float64 kernels.

    Consumer Intel GPUs (Arc A-series, Battlemage) report ``has_fp64=0`` and
    raise ``RuntimeError: Required aspect fp64 is not supported on the
    device`` on the first fp64 op. Code that needs fp64 precision for a small
    setup computation should build it on CPU and downcast before transfer.
    """
    dev = as_device(device)
    if dev.type != "xpu":
        return True
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return True
    props = torch.xpu.get_device_properties(dev.index or 0)
    return bool(getattr(props, "has_fp64", False))
