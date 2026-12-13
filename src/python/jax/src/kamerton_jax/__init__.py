"""Kamerton JAX engine operations and user-overridable GPU allocator defaults."""

from __future__ import annotations

import os

_DEFAULT_XLA_PREALLOCATE = "false"
_DEFAULT_XLA_MEM_FRACTION = "0.25"


def _apply_default_gpu_memory_environment() -> None:
    """Disable upfront XLA GPU preallocation and cap the fraction unless overridden."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", _DEFAULT_XLA_PREALLOCATE)
    if (
        "XLA_CLIENT_MEM_FRACTION" not in os.environ
        and "XLA_PYTHON_CLIENT_MEM_FRACTION" not in os.environ
    ):
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = _DEFAULT_XLA_MEM_FRACTION


_apply_default_gpu_memory_environment()

__all__: list[str] = []
