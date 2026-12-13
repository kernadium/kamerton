"""Given/When/Then refusal contracts for the Torch optimizer step-program adapter.

Every defect is the smallest adjacent invalid input or one device-boundary fault: a request that
differs from its authenticated signature, extents outside the cohort signature, a program that
reports invalid state, a failing backend seam, or an output that is not fresh exact storage. The
device programs are the CPU structural doubles of
tests/optimizer/optimizer_program_adapter_test_support.py.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import NoReturn

import pytest
import torch

from kamerton_triton._internal import optimizer_step_adapter, torch_backend
from kamerton_triton._internal.optimizer_step_adapter import TorchOptimizerStepDeviceOperations
from kamerton_triton.configuration import TensorShape
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.optimizer.errors import OptimizerDeviceOperationError
from kamerton_triton.optimizer.program_ports import OptimizerProgramRequest
from tests.optimizer.optimizer_program_adapter_test_support import (
    UPDATE_SHAPE,
    FakeProgramModule,
    adamw32_request,
    fp32_view,
    hybrid_request,
    install_program_boundary,
    products_request,
    update_scalars,
)

_INPUT_REFUSAL = "optimizer program input differs from its authenticated signature"
_EXTENT_REFUSAL = "optimizer program extents differ from their parameter/cohort signature"


def _padded_gradient() -> TensorView:
    storage = torch.zeros((301,), dtype=torch.float32)
    return torch_backend.admit_tensor(
        storage[:300].view(UPDATE_SHAPE), NormalizedLayoutTransform.identity(2)
    )


def _transposed_gradient() -> TensorView:
    tensor = torch.zeros((100, 3), dtype=torch.float32).transpose(0, 1)
    return torch_backend.admit_tensor(tensor, NormalizedLayoutTransform((1, 0), (1, 1)))


def _hybrid_with_three_scales() -> OptimizerProgramRequest:
    return replace(
        hybrid_request(),
        first_moment_scale=fp32_view((3,)),
        second_moment_scale=fp32_view((3,)),
        scale_shape=TensorShape((3,)),
    )


def _one_shared_storage() -> Callable[..., torch.Tensor]:
    shared = torch.zeros(UPDATE_SHAPE, dtype=torch.float32)
    return lambda *_request: shared


def _anchor_storage(reference: TensorView, *_request: object) -> torch.Tensor:
    return torch_backend.logical_tensor(reference)


def _single_element(*_request: object) -> torch.Tensor:
    return torch.zeros((1,), dtype=torch.float32)


class WhenNativeParameterOffsetLimitsAreChecked:
    @pytest.mark.parametrize(
        "element_count,expected_refusal",
        (
            pytest.param((1 << 31) - 1, False, id="signed32-count-limit"),
            pytest.param(1 << 31, True, id="above-signed32-count-limit"),
        ),
    )
    def should_bound_native_parameter_offsets_before_execution(
        self, monkeypatch: pytest.MonkeyPatch, element_count: int, expected_refusal: bool
    ) -> None:
        # Given: actual CPU input views and large metadata only; no large array is allocated.
        request = replace(
            adamw32_request(),
            shape=TensorShape((element_count,)),
            scalars=replace(
                update_scalars(),
                element_count=element_count,
                cohort_base=0,
                cohort_by_modulus=True,
                cohort_modulus=1,
            ),
        )
        monkeypatch.setattr(
            optimizer_step_adapter,
            "authenticate_optimizer_input_views",
            lambda _signature, _message: request.parameter,
        )
        # When: the native adapter reaches its actual extent check without executing a kernel.
        if expected_refusal:
            with pytest.raises(OptimizerDeviceOperationError) as refused:
                optimizer_step_adapter._authenticate_inputs(request)
            # Then: counts beyond the signed32 parameter-offset route refuse with native text.
            assert str(refused.value) == _EXTENT_REFUSAL
        else:
            anchor = optimizer_step_adapter._authenticate_inputs(request)
            # The boundary count is admitted as metadata, not physical array qualification.
            assert anchor is request.parameter


class WhenAStepProgramRequestFailsAuthentication:
    @pytest.mark.parametrize(
        "defective_gradient",
        (
            pytest.param(lambda: fp32_view((100, 3)), id="foreign-shape"),
            pytest.param(_padded_gradient, id="storage-beyond-shape"),
            pytest.param(
                lambda: torch_backend.admit_contiguous_tensor(
                    torch.zeros(UPDATE_SHAPE, dtype=torch.bfloat16)
                ),
                id="bfloat16-storage",
            ),
            pytest.param(_transposed_gradient, id="transposed-layout"),
            pytest.param(
                lambda: torch_backend.admit_contiguous_tensor(
                    torch.zeros(UPDATE_SHAPE, requires_grad=True)
                ),
                id="autograd-request",
            ),
        ),
    )
    def should_refuse_before_any_launch_when_one_input_differs_from_its_signature(
        self,
        monkeypatch: pytest.MonkeyPatch,
        defective_gradient: Callable[[], TensorView],
    ) -> None:
        # Given: an AdamW32 request whose gradient carries exactly one defect
        programs = FakeProgramModule()
        install_program_boundary(monkeypatch, programs)
        request = replace(adamw32_request(), gradient=defective_gradient())

        # When: the adapter authenticates the request
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerStepDeviceOperations().execute_optimizer_program(request)

        # Then: the input signature refusal is raised and no program was launched
        assert str(refused.value) == _INPUT_REFUSAL
        assert programs.launches == []

    def should_refuse_an_input_that_aliases_another_input(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an AdamW32 request whose gradient is the parameter storage itself
        programs = FakeProgramModule()
        install_program_boundary(monkeypatch, programs)
        base = adamw32_request()
        request = replace(base, gradient=base.parameter)

        # When: the adapter authenticates the request
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerStepDeviceOperations().execute_optimizer_program(request)

        # Then: aliasing is an input signature refusal and nothing launched
        assert str(refused.value) == _INPUT_REFUSAL
        assert programs.launches == []

    @pytest.mark.parametrize(
        ("seam", "verdict"),
        (
            pytest.param("has_executable_gpu_device", lambda _view: False, id="no-executable"),
            pytest.param("same_device", lambda _left, _right: False, id="foreign-device"),
        ),
    )
    def should_refuse_when_the_device_boundary_rejects_an_input(
        self,
        monkeypatch: pytest.MonkeyPatch,
        seam: str,
        verdict: Callable[..., bool],
    ) -> None:
        # Given: an exact request whose device boundary reports one negative predicate
        programs = FakeProgramModule()
        install_program_boundary(monkeypatch, programs)
        monkeypatch.setattr(torch_backend, seam, verdict)

        # When: the adapter authenticates the request
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerStepDeviceOperations().execute_optimizer_program(adamw32_request())

        # Then: the device predicate is an input signature refusal before any launch
        assert str(refused.value) == _INPUT_REFUSAL
        assert programs.launches == []

    @pytest.mark.parametrize(
        "build",
        (
            pytest.param(
                lambda: replace(
                    adamw32_request(), scalars=replace(update_scalars(), element_count=299)
                ),
                id="element-count",
            ),
            pytest.param(
                lambda: replace(
                    adamw32_request(), scalars=replace(update_scalars(), cohort_base=3)
                ),
                id="division-cohort-window",
            ),
            pytest.param(
                lambda: replace(
                    adamw32_request(),
                    scalars=replace(update_scalars(), cohort_by_modulus=True, cohort_modulus=5),
                ),
                id="modulus-cohort-window",
            ),
            pytest.param(_hybrid_with_three_scales, id="q8-scale-count"),
            pytest.param(
                lambda: replace(
                    adamw32_request(),
                    scalars=replace(update_scalars(), cohort_by_modulus=True, cohort_modulus=299),
                ),
                id="wrapped-modulus-maximum-before-last-offset",
            ),
        ),
    )
    def should_refuse_extents_that_differ_from_the_parameter_and_cohort_signature(
        self,
        monkeypatch: pytest.MonkeyPatch,
        build: Callable[[], OptimizerProgramRequest],
    ) -> None:
        # Given: authentic inputs whose scalar extents address outside their signature
        programs = FakeProgramModule()
        install_program_boundary(monkeypatch, programs)
        request = build()

        # When: the adapter checks the program extents
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerStepDeviceOperations().execute_optimizer_program(request)

        # Then: the extent refusal is raised before any launch
        assert str(refused.value) == _EXTENT_REFUSAL
        assert programs.launches == []

    def should_refuse_a_request_that_is_not_an_exact_program_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a foreign object offered as a program request
        programs = FakeProgramModule()
        install_program_boundary(monkeypatch, programs)
        foreign = object()

        # When: the adapter receives it
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerStepDeviceOperations().execute_optimizer_program(
                foreign  # type: ignore[arg-type]  # negative control: a foreign request object
            )

        # Then: the exact-type refusal precedes any device work
        assert str(refused.value) == "optimizer program request must be exact"
        assert programs.launches == []


class WhenAStepProgramFailsOrPublishesADefectiveOutput:
    @pytest.mark.parametrize(
        ("build", "refusing"),
        (
            pytest.param(products_request, "advance_cohort_products", id="products"),
            pytest.param(adamw32_request, "update_parameter", id="adamw32"),
            pytest.param(hybrid_request, "decode_blockwise_moments", id="hybrid-decode"),
        ),
    )
    def should_refuse_publication_when_a_program_sets_the_status_flag(
        self,
        monkeypatch: pytest.MonkeyPatch,
        build: Callable[[], OptimizerProgramRequest],
        refusing: str,
    ) -> None:
        # Given: one program that reports nonfinite or invalid resident state
        programs = FakeProgramModule(refusing=refusing)
        completed = install_program_boundary(monkeypatch, programs)
        request = build()

        # When: the adapter completes the stream and reads the flag
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerStepDeviceOperations().execute_optimizer_program(request)

        # Then: no receipt is published, after the stream completed once
        assert str(refused.value) == (
            "optimizer device program refused nonfinite or invalid resident state"
        )
        assert len(completed) == 1 and completed[0] is request.input_views[0]

    def should_chain_the_launch_failure_without_completing_the_stream(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an update program whose launch fails
        programs = FakeProgramModule(failing="update_parameter")
        completed = install_program_boundary(monkeypatch, programs)

        # When: the adapter executes an AdamW32 request
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerStepDeviceOperations().execute_optimizer_program(adamw32_request())

        # Then: the failure is typed, keeps its cause and the stream was never completed
        assert str(refused.value) == "optimizer device program allocation/launch/completion failed"
        assert type(refused.value.__cause__) is RuntimeError
        assert completed == []

    @pytest.mark.parametrize(
        ("seam", "failure"),
        (
            pytest.param("allocate_tensor", MemoryError("output exhausted"), id="allocation"),
            pytest.param("allocate_control_flag", MemoryError("flag exhausted"), id="flag"),
            pytest.param("bind_fp32_scalars", ValueError("scalar refused"), id="scalar-binding"),
            pytest.param(
                "synchronize_current_stream", RuntimeError("stream lost"), id="stream-completion"
            ),
            pytest.param("read_control_flag", TypeError("flag unreadable"), id="flag-readback"),
        ),
    )
    def should_chain_one_backend_failure_as_a_typed_device_refusal(
        self,
        monkeypatch: pytest.MonkeyPatch,
        seam: str,
        failure: Exception,
    ) -> None:
        # Given: one backend seam that raises during AdamW32 execution
        install_program_boundary(monkeypatch, FakeProgramModule())

        def fail(*_arguments: object) -> NoReturn:
            raise failure

        monkeypatch.setattr(torch_backend, seam, fail)

        # When: the adapter executes the request
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerStepDeviceOperations().execute_optimizer_program(adamw32_request())

        # Then: the refusal is typed and retains the exact backend failure as its cause
        assert str(refused.value) == "optimizer device program allocation/launch/completion failed"
        assert refused.value.__cause__ is failure

    @pytest.mark.parametrize(
        "allocator",
        (
            pytest.param(lambda: _anchor_storage, id="input-storage"),
            pytest.param(_one_shared_storage, id="one-shared-storage"),
            pytest.param(lambda: _single_element, id="foreign-shape"),
        ),
    )
    def should_refuse_an_output_that_is_not_fresh_exact_storage(
        self,
        monkeypatch: pytest.MonkeyPatch,
        allocator: Callable[[], Callable[..., torch.Tensor]],
    ) -> None:
        # Given: an allocator that hands out outputs violating the fresh-output signature
        programs = FakeProgramModule()
        install_program_boundary(monkeypatch, programs)
        monkeypatch.setattr(torch_backend, "allocate_tensor", allocator())

        # When: the adapter authenticates the program outputs
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            TorchOptimizerStepDeviceOperations().execute_optimizer_program(adamw32_request())

        # Then: publication is refused after the launches completed
        assert str(refused.value) == "optimizer program output differs from its fresh signature"
        assert [kernel for kernel, _grid in programs.kernels()] == [
            "clear_status",
            "update_parameter",
        ]
