"""Device-boundary doubles shared by the activation and loss host-contract tests.

Only boundary seams are replaced here: the lazy import of a project-owned Triton module (Triton is
made discoverable and the import resolves to a double, so the real device IR is never loaded on
either host), the public TensorView admission recorder, backend allocation failures, and a
structural double of the finite-scan module's clear and publication-scan kernels. Every double runs
on CPU tensors, so the same tests behave identically on the CPU host and the ROCm host.
"""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable
from typing import NoReturn

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import TensorView
from kamerton_triton.kernels import _finite_scan
from tests.kernels.kernel_launch_test_support import FakeKernel


def raise_on_call(error: BaseException) -> Callable[..., NoReturn]:
    """Return one backend seam replacement that raises the injected failure on every call."""

    def fail(*_arguments: object, **_keywords: object) -> NoReturn:
        raise error

    return fail


def record_publications(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Record every private tensor offered to the public TensorView admission boundary."""

    published: list[object] = []
    original = torch_backend.admit_contiguous_tensor

    def publish(tensor: object) -> TensorView:
        published.append(tensor)
        return original(tensor)

    monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", publish)
    return published


def install_discoverable_import(
    monkeypatch: pytest.MonkeyPatch,
    outcome: object,
) -> list[str]:
    """Make Triton discoverable and resolve the project-module import to one outcome.

    An exception outcome is raised by the import; any other outcome is returned as the imported
    module. The requested module names are recorded in call order.
    """

    requested: list[str] = []

    def import_module(name: str) -> object:
        requested.append(name)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: object())
    monkeypatch.setattr(importlib, "import_module", import_module)
    return requested


def status_flag(value: int) -> torch.Tensor:
    """Return one CPU int32 control flag holding the given device status."""

    return torch.tensor(value, dtype=torch.int32)


class FakePublicationScanModule:
    """Structural double of the clear-flag and fp32/bf16 publication-scan device kernels."""

    def __init__(self, *, launch_error: BaseException | None = None) -> None:
        self.launches: list[tuple[int, int]] = []
        self._launch_error = launch_error
        self._clear_flag_kernel = FakeKernel(self._clear)
        self._scan_fp32_nonfinite_kernel = FakeKernel(self._scan)

    def _clear(self, flag: torch.Tensor) -> None:
        flag.fill_(0)

    def _scan(
        self,
        storage: torch.Tensor,
        flag: torch.Tensor,
        element_count: int,
        *,
        block_size: int,
    ) -> None:
        if self._launch_error is not None:
            raise self._launch_error
        self.launches.append((element_count, block_size))
        if not bool(torch.isfinite(storage[:element_count]).all()):
            flag.fill_(1)


def install_publication_scan_route(
    monkeypatch: pytest.MonkeyPatch,
    module: FakePublicationScanModule,
) -> FakePublicationScanModule:
    """Expose an executable-device predicate and the scan double as the finite-scan module."""

    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(_finite_scan, "load_kernel_module", lambda: module)
    return module
