"""Given/When/Then contract: dense, residual and RMSNorm reauthenticate every live binding at entry.

LAYOUT-001 makes an operator validate its preconditions before use. Every other Triton operator
already reauthenticates each operand's live framework binding against its detached descriptor
before reading a descriptor field; this contract holds the dense, residual and RMSNorm entries to
the same rule. Each case changes one operand's live binding after admission, either its metadata
(resize) or its storage (a fresh allocation of the same shape), and requires the named
TensorViewError before any kernel launch or result publication. The kernel modules are recording
doubles behind the CPU device predicate; no numerical work is done or claimed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    NormalizedLayoutTransform,
    TensorView,
    TensorViewError,
    TensorViewErrorCode,
)
from kamerton_triton.kernels import (
    KernelExecutionScope,
    dense_backward,
    dense_forward,
    residual_backward,
    residual_forward,
    rms_norm_backward,
    rms_norm_forward,
)
from kamerton_triton.kernels.dense import dense as dense_module
from kamerton_triton.kernels.residual import residual as residual_module
from kamerton_triton.kernels.rms_norm import _rms_norm_support as rms_norm_support
from tests.kernels.kernel_launch_test_support import consume_compile_policy

_EXPECTED: Final = {
    "metadata": TensorViewErrorCode.SHAPE_MISMATCH,
    "storage": TensorViewErrorCode.STORAGE_IDENTITY_MISMATCH,
}


def _clear_flag(*arguments: object, **_keywords: object) -> None:
    flag = arguments[0]
    assert isinstance(flag, torch.Tensor)
    flag.fill_(0)


def _rms_norm_forward(*arguments: object, **keywords: object) -> None:
    """Structural forward receipt only: zero outputs, unit statistics, clean flag."""

    normalized, mean_square, inverse, flag = arguments[3:7]
    assert isinstance(normalized, torch.Tensor) and isinstance(flag, torch.Tensor)
    normalized.zero_()
    if keywords["retain_statistics"]:
        assert isinstance(mean_square, torch.Tensor) and isinstance(inverse, torch.Tensor)
        mean_square.fill_(1.0)
        inverse.fill_(1.0)


_BEHAVIOURS: Final[dict[str, Callable[..., None]]] = {
    "_clear_flag_kernel": _clear_flag,
    "_rms_norm_forward_kernel": _rms_norm_forward,
}


class _RecordingModule:
    """Record every kernel launch; only the structural forward receipts do anything."""

    def __init__(self) -> None:
        self.launches: list[str] = []

    def __getattr__(self, name: str) -> object:
        if not name.endswith("_kernel"):
            raise AttributeError(name)
        launches = self.launches
        behaviour = _BEHAVIOURS.get(name)

        class _Kernel:
            def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
                def launch(*arguments: object, **keywords: object) -> None:
                    remaining = consume_compile_policy(keywords)
                    launches.append(name)
                    if behaviour is not None:
                        behaviour(*arguments, **remaining)

                return launch

        return _Kernel()


def _view(values: object) -> TensorView:
    tensor = torch.tensor(values, dtype=torch.float32)
    return torch_backend.admit_tensor(tensor, NormalizedLayoutTransform.identity(tensor.dim()))


def _stale(view: TensorView, mutation: str) -> None:
    tensor = torch_backend.logical_tensor(view)
    if mutation == "metadata":
        tensor.resize_(tensor.numel() + 1)
        return
    replacement = torch.empty_like(tensor)
    tensor.set_(replacement.untyped_storage(), 0, replacement.size(), replacement.stride())


def _install(monkeypatch: pytest.MonkeyPatch) -> tuple[_RecordingModule, list[object]]:
    module = _RecordingModule()
    published: list[object] = []
    original = torch_backend.admit_contiguous_tensor

    def publish(tensor: object) -> TensorView:
        published.append(tensor)
        return original(tensor)

    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(dense_module, "_load_kernel_module", lambda: module)
    monkeypatch.setattr(residual_module, "_load_kernel_module", lambda: module)
    monkeypatch.setattr(rms_norm_support, "load_kernel_module", lambda: module)
    monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", publish)
    return module, published


def _scope() -> KernelExecutionScope:
    return KernelExecutionScope("entry_reauthentication", "a" * 64)


def _dense_forward_operands() -> dict[str, TensorView]:
    return {
        "input": _view([[1.0, 2.0], [3.0, 4.0]]),
        "weight": _view([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        "bias": _view([0.5, -1.0, 2.0]),
    }


def _dense_backward_operands() -> dict[str, TensorView]:
    return {
        "input": _view([[1.0, 2.0], [3.0, 4.0]]),
        "weight": _view([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        "result_gradient": _view([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
    }


def _residual_operands() -> dict[str, TensorView]:
    return {
        "residual_stream": _view([[1.0, 2.0], [3.0, 4.0]]),
        "down_projection": _view([[0.5, 0.5], [0.5, 0.5]]),
    }


def _rms_norm_operands() -> dict[str, TensorView]:
    return {
        "residual_stream": _view([[1.0, 2.0], [3.0, 4.0]]),
        "normalization_scale": _view([1.0, 1.0]),
    }


class WhenADenseOperandBindingChangesAfterAdmission:
    @pytest.mark.parametrize(
        "mutation",
        [
            pytest.param("metadata", id="resized_metadata"),
            pytest.param("storage", id="replaced_storage"),
        ],
    )
    @pytest.mark.parametrize(
        "role",
        (
            pytest.param("input", id="input"),
            pytest.param("weight", id="weight"),
            pytest.param("bias", id="bias"),
        ),
    )
    def should_refuse_dense_forward_before_any_launch(
        self, monkeypatch: pytest.MonkeyPatch, role: str, mutation: str
    ) -> None:
        # Given: admitted dense operands and one role's live binding changed afterwards
        module, published = _install(monkeypatch)
        operands = _dense_forward_operands()
        _stale(operands[role], mutation)

        # When: dense forward enters
        with pytest.raises(TensorViewError) as refused:
            dense_forward(operands["input"], operands["weight"], operands["bias"])

        # Then: the named layout refusal precedes every launch and publication
        assert refused.value.code is _EXPECTED[mutation]
        assert module.launches == [] and published == []

    @pytest.mark.parametrize(
        "mutation",
        [
            pytest.param("metadata", id="resized_metadata"),
            pytest.param("storage", id="replaced_storage"),
        ],
    )
    @pytest.mark.parametrize(
        "role",
        (
            pytest.param("input", id="input"),
            pytest.param("weight", id="weight"),
            pytest.param("result_gradient", id="result_gradient"),
        ),
    )
    def should_refuse_dense_backward_before_any_launch(
        self, monkeypatch: pytest.MonkeyPatch, role: str, mutation: str
    ) -> None:
        # Given: admitted dense backward operands and one role's live binding changed afterwards
        module, published = _install(monkeypatch)
        operands = _dense_backward_operands()
        _stale(operands[role], mutation)

        # When: dense backward enters
        with pytest.raises(TensorViewError) as refused:
            dense_backward(operands["input"], operands["weight"], operands["result_gradient"])

        # Then: the named layout refusal precedes every launch and publication
        assert refused.value.code is _EXPECTED[mutation]
        assert module.launches == [] and published == []


class WhenAResidualOperandBindingChangesAfterAdmission:
    @pytest.mark.parametrize(
        "mutation",
        [
            pytest.param("metadata", id="resized_metadata"),
            pytest.param("storage", id="replaced_storage"),
        ],
    )
    @pytest.mark.parametrize(
        "role",
        (
            pytest.param("residual_stream", id="residual_stream"),
            pytest.param("down_projection", id="down_projection"),
        ),
    )
    def should_refuse_residual_forward_before_any_launch(
        self, monkeypatch: pytest.MonkeyPatch, role: str, mutation: str
    ) -> None:
        # Given: admitted residual operands and one role's live binding changed afterwards
        module, published = _install(monkeypatch)
        operands = _residual_operands()
        _stale(operands[role], mutation)

        # When: residual forward enters
        with pytest.raises(TensorViewError) as refused:
            residual_forward(operands["residual_stream"], operands["down_projection"])

        # Then: the named layout refusal precedes every launch and publication
        assert refused.value.code is _EXPECTED[mutation]
        assert module.launches == [] and published == []

    @pytest.mark.parametrize(
        "mutation",
        [
            pytest.param("metadata", id="resized_metadata"),
            pytest.param("storage", id="replaced_storage"),
        ],
    )
    def should_refuse_residual_backward_before_any_launch(
        self, monkeypatch: pytest.MonkeyPatch, mutation: str
    ) -> None:
        # Given: an admitted result gradient whose live binding changed afterwards
        module, published = _install(monkeypatch)
        gradient = _view([[1.0, 2.0], [3.0, 4.0]])
        _stale(gradient, mutation)

        # When: residual backward enters
        with pytest.raises(TensorViewError) as refused:
            residual_backward(gradient)

        # Then: the named layout refusal precedes every launch and publication
        assert refused.value.code is _EXPECTED[mutation]
        assert module.launches == [] and published == []


class WhenAnRmsNormOperandBindingChangesAfterAdmission:
    @pytest.mark.parametrize(
        "mutation",
        [
            pytest.param("metadata", id="resized_metadata"),
            pytest.param("storage", id="replaced_storage"),
        ],
    )
    @pytest.mark.parametrize(
        "role",
        (
            pytest.param("residual_stream", id="residual_stream"),
            pytest.param("normalization_scale", id="normalization_scale"),
        ),
    )
    def should_refuse_rms_norm_forward_before_any_launch(
        self, monkeypatch: pytest.MonkeyPatch, role: str, mutation: str
    ) -> None:
        # Given: admitted RMSNorm operands and one role's live binding changed afterwards
        module, published = _install(monkeypatch)
        operands = _rms_norm_operands()
        _stale(operands[role], mutation)

        # When: RMSNorm forward enters
        with pytest.raises(TensorViewError) as refused:
            rms_norm_forward(
                operands["residual_stream"], operands["normalization_scale"], 1.0e-6, _scope()
            )

        # Then: the named layout refusal precedes every launch and publication
        assert refused.value.code is _EXPECTED[mutation]
        assert module.launches == [] and published == []

    @pytest.mark.parametrize(
        "mutation",
        [
            pytest.param("metadata", id="resized_metadata"),
            pytest.param("storage", id="replaced_storage"),
        ],
    )
    def should_refuse_rms_norm_backward_before_any_launch_and_keep_the_cache(
        self, monkeypatch: pytest.MonkeyPatch, mutation: str
    ) -> None:
        # Given: one structural forward cache and a result gradient changed after admission
        module, published = _install(monkeypatch)
        operands = _rms_norm_operands()
        scope = _scope()
        forward = rms_norm_forward(
            operands["residual_stream"], operands["normalization_scale"], 1.0e-6, scope
        )
        module.launches.clear()
        published.clear()
        gradient = _view([[1.0, 1.0], [1.0, 1.0]])
        _stale(gradient, mutation)

        # When: RMSNorm backward enters
        with pytest.raises(TensorViewError) as refused:
            rms_norm_backward(forward.cache, gradient, scope)

        # Then: the refusal precedes every launch, publication and cache claim
        assert refused.value.code is _EXPECTED[mutation]
        assert module.launches == [] and published == []
        rms_norm_backward(forward.cache, _view([[1.0, 1.0], [1.0, 1.0]]), scope)
