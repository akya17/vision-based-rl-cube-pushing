"""PyTorch device selection (provided): the requested device if this machine has it, otherwise the CPU.

The configs (``device: cuda``) and the defaults of the package ask for the NVIDIA GPU. On a machine without one -
no NVIDIA GPU, or a CPU-only build of PyTorch - every such request falls back to the CPU (with one warning) instead
of failing, so the same configs and checkpoints work everywhere. ``DEFAULT_DEVICE`` is this machine's default.

Used by :class:`panda_rl.config.PPOConfig` / :class:`~panda_rl.config.SACConfig` (their ``device`` is resolved when
they are created), by checkpoint loading (:func:`panda_rl.checkpoint.read_policy_config`, hence ``load_policy`` and
the scripts) and as the default ``device`` of the tensors and buffers you create.
"""
from __future__ import annotations

import functools
import warnings

import torch

__all__ = ["DEFAULT_DEVICE", "resolve_device"]


@functools.lru_cache(maxsize=None)
def _available(kind: str) -> bool:
    if kind == "cuda":
        return bool(torch.cuda.is_available())
    if kind == "mps":
        mps = getattr(torch.backends, "mps", None)
        return bool(mps is not None and mps.is_available())
    return True


_WARNED: set[str] = set()


def resolve_device(device: str | torch.device | None = None) -> str:
    """``device`` (e.g. ``"cuda"``, ``"cuda:0"``, ``"cpu"``) if PyTorch can use it on this machine, else ``"cpu"``;
    ``None`` gives :data:`DEFAULT_DEVICE`. Warns once per unavailable device."""
    if device is None:
        return DEFAULT_DEVICE
    name = str(device)
    kind = name.split(":", 1)[0]
    if kind in ("cuda", "mps") and not _available(kind):
        if name not in _WARNED:
            _WARNED.add(name)
            warnings.warn(f"PyTorch device {name!r} is not available on this machine: using the CPU", stacklevel=2)
        return "cpu"
    return name


#: ``"cuda"`` if this machine has a usable GPU, else ``"cpu"``
DEFAULT_DEVICE: str = "cuda" if _available("cuda") else "cpu"
