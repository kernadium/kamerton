"""Exact process identity required by every CPU PyTorch witness leg."""

import sys
from typing import Final

import numpy
import torch

PYTORCH_ENVIRONMENT_ID: Final = "pytorch_2_15_0_cpu_python_3_14_numpy_2_5_5_single_thread_v1"
PYTORCH_CPU_THREAD_PROFILE_ID: Final = "single_thread_reference_v1"
PYTORCH_INTRA_OP_THREADS: Final = 1
PYTORCH_INTER_OP_THREADS: Final = 1
PYTORCH_WHEEL_SHA256: Final = "f089c94912c955269a20e5fee6b6a371209b610849c9ece26e908a748d87a723"
# Contract: the project's CPython minor version; the witness report records the patch.
_PYTHON_VERSION: Final = (3, 14)
_NUMPY_VERSION: Final = "2.5.5"
_TORCH_VERSION: Final = "2.15.0+cpu"
_TORCH_GIT_VERSION: Final = "d0f2af8b66b20da4baa50644c0cd3f887a2eae2e"


class WitnessEnvironmentError(RuntimeError):
    """The process does not match the pinned PyTorch witness runtime."""


def _require_pinned_versions() -> None:
    """Refuse an unpinned process before changing its thread configuration."""

    if sys.version_info[:2] != _PYTHON_VERSION:
        required = ".".join(str(part) for part in _PYTHON_VERSION)
        observed = ".".join(str(part) for part in sys.version_info[:3])
        raise WitnessEnvironmentError(
            f"{PYTORCH_ENVIRONMENT_ID} requires Python {required}, got {observed}"
        )
    if numpy.__version__ != _NUMPY_VERSION:
        raise WitnessEnvironmentError(
            f"{PYTORCH_ENVIRONMENT_ID} requires NumPy {_NUMPY_VERSION}, got {numpy.__version__}"
        )
    if torch.__version__ != _TORCH_VERSION:
        raise WitnessEnvironmentError(
            f"{PYTORCH_ENVIRONMENT_ID} requires Torch {_TORCH_VERSION}, got {torch.__version__}"
        )
    if torch.version.git_version != _TORCH_GIT_VERSION:
        raise WitnessEnvironmentError(
            f"{PYTORCH_ENVIRONMENT_ID} requires Torch git {_TORCH_GIT_VERSION}, "
            f"got {torch.version.git_version}"
        )
    if torch.version.cuda is not None or torch.version.hip is not None:
        raise WitnessEnvironmentError(f"{PYTORCH_ENVIRONMENT_ID} requires a CPU-only Torch build")


def require_pinned_runtime() -> None:
    """Verify versions and the initialized profile without changing a running process."""

    _require_pinned_versions()
    if (
        torch.get_num_threads() != PYTORCH_INTRA_OP_THREADS
        or torch.get_num_interop_threads() != PYTORCH_INTER_OP_THREADS
    ):
        raise WitnessEnvironmentError(
            f"{PYTORCH_ENVIRONMENT_ID} requires intra-op=1 and inter-op=1 threads"
        )


def _initialize_pinned_runtime() -> None:
    """Establish the reference profile once, at import and before witness work."""

    _require_pinned_versions()
    try:
        # Inter-op initialization fails if parallel work already began; never ignore that failure.
        torch.set_num_interop_threads(PYTORCH_INTER_OP_THREADS)
        torch.set_num_threads(PYTORCH_INTRA_OP_THREADS)
    except RuntimeError as error:
        raise WitnessEnvironmentError(
            "the single-thread witness profile must initialize before parallel work"
        ) from error
    require_pinned_runtime()


_initialize_pinned_runtime()


__all__ = [
    "PYTORCH_CPU_THREAD_PROFILE_ID",
    "PYTORCH_ENVIRONMENT_ID",
    "PYTORCH_INTER_OP_THREADS",
    "PYTORCH_INTRA_OP_THREADS",
    "PYTORCH_WHEEL_SHA256",
    "WitnessEnvironmentError",
    "require_pinned_runtime",
]
