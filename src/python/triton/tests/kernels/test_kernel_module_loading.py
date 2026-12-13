"""Given/When/Then tests for every Triton kernel's lazy device-module loader."""

from __future__ import annotations

import importlib
import importlib.util
from collections.abc import Callable
from dataclasses import dataclass

import pytest

from kamerton_triton.kernels import KernelError, KernelErrorCode, _finite_scan
from kamerton_triton.kernels.activation import _activation_support as activation_support
from kamerton_triton.kernels.conversion import (
    _dtype_conversion_support as dtype_conversion_support,
)
from kamerton_triton.kernels.dense import dense as dense_module
from kamerton_triton.kernels.matrix import (
    _matrix_multiplication_support as matrix_multiplication_support,
)
from kamerton_triton.kernels.mean_squared_error import (
    _mean_squared_error_support as mean_squared_error_support,
)
from kamerton_triton.kernels.residual import residual as residual_module
from kamerton_triton.kernels.rms_norm import _rms_norm_support as rms_norm_support
from kamerton_triton.kernels.softmax_cross_entropy import (
    _softmax_cross_entropy_support as softmax_cross_entropy_support,
)
from tests.kernels.foundation_kernel_losses_boundary_test_support import (
    install_discoverable_import,
)


@dataclass(frozen=True, slots=True)
class _KernelLoader:
    """One kernel's loader, the project module it must import and its refusal text."""

    load: Callable[[], object]
    module_name: str
    refusal: str


@pytest.mark.parametrize(
    "kernel_loader",
    (
        pytest.param(
            _KernelLoader(
                activation_support.load_kernel_module,
                "kamerton_triton.kernels.activation._activation_triton",
                "the Triton activation kernel module could not load",
            ),
            id="activation",
        ),
        pytest.param(
            _KernelLoader(
                dense_module._load_kernel_module,
                "kamerton_triton.kernels.dense._dense_triton",
                "the Triton dense kernel module could not load",
            ),
            id="dense",
        ),
        pytest.param(
            _KernelLoader(
                dtype_conversion_support.load_kernel_module,
                "kamerton_triton.kernels.conversion._dtype_conversion_triton",
                "the Triton dtype-conversion kernel module could not load",
            ),
            id="dtype-conversion",
        ),
        pytest.param(
            _KernelLoader(
                _finite_scan.load_kernel_module,
                "kamerton_triton.kernels._finite_scan_triton",
                "the Triton finite-scan kernel module could not load",
            ),
            id="finite-scan",
        ),
        pytest.param(
            _KernelLoader(
                matrix_multiplication_support.load_kernel_module,
                "kamerton_triton.kernels.dense._dense_triton",
                "the shared Triton matrix kernel module could not load",
            ),
            id="matrix-multiplication",
        ),
        pytest.param(
            _KernelLoader(
                mean_squared_error_support.load_kernel_module,
                "kamerton_triton.kernels.mean_squared_error._mean_squared_error_triton",
                "the Triton mean-squared-error kernel module could not load",
            ),
            id="mean-squared-error",
        ),
        pytest.param(
            _KernelLoader(
                residual_module._load_kernel_module,
                "kamerton_triton.kernels.residual._residual_triton",
                "the Triton residual kernel module could not load",
            ),
            id="residual",
        ),
        pytest.param(
            _KernelLoader(
                rms_norm_support.load_kernel_module,
                "kamerton_triton.kernels.rms_norm._rms_norm_triton",
                "the Triton RMSNorm kernel module could not load",
            ),
            id="rms-norm",
        ),
        pytest.param(
            _KernelLoader(
                softmax_cross_entropy_support.load_kernel_module,
                "kamerton_triton.kernels.softmax_cross_entropy._softmax_cross_entropy_triton",
                "the Triton softmax-cross-entropy module could not load",
            ),
            id="softmax-cross-entropy",
        ),
    ),
)
class WhenAKernelResolvesItsDeviceModule:
    def should_import_and_return_exactly_its_own_project_module(
        self,
        monkeypatch: pytest.MonkeyPatch,
        kernel_loader: _KernelLoader,
    ) -> None:
        # Given: a discoverable Triton runtime and one importable project kernel module
        kernel_module = object()
        requested = install_discoverable_import(monkeypatch, kernel_module)

        # When: the kernel boundary resolves its device IR
        observed = kernel_loader.load()

        # Then: exactly the kernel's own project module is imported and returned
        assert observed is kernel_module
        assert requested == [kernel_loader.module_name]

    @pytest.mark.parametrize(
        "failure_type",
        (
            pytest.param(ImportError, id="python-import-failure"),
            pytest.param(OSError, id="native-loader-failure"),
            pytest.param(RuntimeError, id="runtime-failure"),
        ),
    )
    def should_refuse_each_loader_failure_with_the_typed_runtime_refusal(
        self,
        monkeypatch: pytest.MonkeyPatch,
        kernel_loader: _KernelLoader,
        failure_type: type[Exception],
    ) -> None:
        # Given: a discoverable Triton runtime whose project-module import fails
        loader_error = failure_type("synthetic loader failure")
        install_discoverable_import(monkeypatch, loader_error)

        # When: the kernel boundary resolves its device IR
        with pytest.raises(KernelError) as raised:
            kernel_loader.load()

        # Then: the failure is refused with the typed code and the kernel's own text, cause kept
        assert raised.value.code is KernelErrorCode.TRITON_RUNTIME_UNAVAILABLE
        assert str(raised.value) == f"{kernel_loader.refusal}: {loader_error}"
        assert raised.value.__cause__ is loader_error

    def should_refuse_before_any_import_when_the_triton_runtime_is_absent(
        self,
        monkeypatch: pytest.MonkeyPatch,
        kernel_loader: _KernelLoader,
    ) -> None:
        # Given: no discoverable Triton runtime, and an import seam that records every request
        requested: list[str] = []

        def record_import(name: str) -> object:
            requested.append(name)
            return object()

        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
        monkeypatch.setattr(importlib, "import_module", record_import)

        # When: the kernel boundary resolves its device IR
        with pytest.raises(KernelError) as raised:
            kernel_loader.load()

        # Then: the missing runtime is refused with no substitute and no project import
        assert raised.value.code is KernelErrorCode.TRITON_RUNTIME_UNAVAILABLE
        assert str(raised.value) == (
            "the Triton runtime is unavailable and no substitute route is permitted"
        )
        assert requested == []
