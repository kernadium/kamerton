"""Given/When/Then executable-device tests for Triton mean-squared error."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
    TensorViewClass,
)
from kamerton_triton.kernels import (
    DIRECT_EXECUTION,
    KernelError,
    KernelErrorCode,
    KernelExecutionScope,
    mean_squared_error_backward,
    mean_squared_error_forward,
)
from tests.kernels.kernel_view_test_support import every_view_class, layout_view, require_gpu
from tests.kernels.mean_squared_error.mean_squared_error_test_support import (
    GENERATION,
    offset_scalar,
    scalar_backward_reference,
    scalar_forward_reference,
)

pytestmark = pytest.mark.rocm

_VIEW_CLASSES = tuple(TensorViewClass)


def _scope(name: str) -> KernelExecutionScope:
    return KernelExecutionScope(name, GENERATION)


def _values(element_count: int) -> tuple[list[float], list[float]]:
    prediction = [((index * 17) % 43 - 21) / 9.0 for index in range(element_count)]
    target = [((index * 11) % 37 - 18) / 13.0 for index in range(element_count)]
    return prediction, target


def _contiguous_view(
    values: list[float],
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> TensorView:
    tensor = torch.tensor(values, dtype=dtype, device=device).reshape(shape)
    return torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(len(shape)),
    )


def _capture_kernel_error(action: Callable[[], object]) -> KernelError:
    try:
        action()
    except KernelError as error:
        return error
    raise AssertionError("expected mean-squared-error execution to fail")


def _assert_loss_within_reduction_envelope(
    actual: float,
    expected: float,
    element_count: int,
) -> None:
    # Provenance derived from TOL-001: factor two covers order-versus-order fp32 accumulation,
    # while four additional ulps cover the square and final division in this focused test.
    unit_roundoff = torch.finfo(torch.float32).eps / 2.0
    scale = max(abs(expected), torch.finfo(torch.float32).tiny)
    limit = (2.0 * element_count + 4.0) * unit_roundoff * scale
    assert abs(actual - expected) <= limit, (actual, expected, limit)


def _assert_gradient_exact(actual: torch.Tensor, expected: list[float]) -> None:
    observed = actual.detach().cpu().to(torch.float32).flatten()
    reference = torch.tensor(expected, dtype=torch.float32)
    assert torch.equal(observed, reference), (observed, reference)


@pytest.mark.parametrize(
    "width",
    (
        pytest.param(3, id="3"),
        pytest.param(65, id="65"),
        pytest.param(1031, id="1031"),
    ),
)
@pytest.mark.parametrize(
    ("dtype", "use_bfloat16_storage"),
    [
        pytest.param(torch.float32, False, id="fp32"),
        pytest.param(torch.bfloat16, True, id="bf16"),
    ],
)
class WhenAwkwardWidthMeanSquaredErrorExecutesOnTriton:
    def should_match_independent_scalar_forward_and_backward(
        self,
        width: int,
        dtype: torch.dtype,
        use_bfloat16_storage: bool,
    ) -> None:
        # Given: an awkward two-row tail and independent per-operation scalar references
        device = require_gpu()
        shape = (2, width)
        element_count = math.prod(shape)
        prediction_values, target_values = _values(element_count)
        prediction = _contiguous_view(
            prediction_values,
            shape,
            dtype=dtype,
            device=device,
        )
        target = _contiguous_view(target_values, shape, dtype=dtype, device=device)
        loss_gradient_value = -0.75
        execution_scope = _scope(f"mse_awkward_{dtype}_{width}")
        expected_loss = scalar_forward_reference(
            prediction_values,
            target_values,
            use_bfloat16_storage=use_bfloat16_storage,
        )
        expected_gradient = scalar_backward_reference(
            prediction_values,
            target_values,
            loss_gradient_value,
            use_bfloat16_storage=use_bfloat16_storage,
        )

        # When: the dedicated two-stage reduction and pointwise reverse kernel execute
        forward = mean_squared_error_forward(prediction, target, execution_scope)
        backward = mean_squared_error_backward(
            forward.cache,
            offset_scalar(loss_gradient_value, device=device),
            execution_scope,
        )

        # Then: fp32 accumulation and fp32-or-bf16 destination stores match the scalar route
        observed_loss = float(torch_backend.logical_tensor(forward.loss).item())
        _assert_loss_within_reduction_envelope(observed_loss, expected_loss, element_count)
        _assert_gradient_exact(
            torch_backend.logical_tensor(backward.prediction_gradient),
            expected_gradient,
        )
        expected_dtype = ElementDataType.BF16 if use_bfloat16_storage else ElementDataType.FP32
        assert forward.loss.descriptor.element_dtype is ElementDataType.FP32
        assert backward.prediction_gradient.descriptor.element_dtype is expected_dtype
        assert forward.execution_disposition == DIRECT_EXECUTION
        assert backward.materialization_record_count == 0


@every_view_class
@pytest.mark.parametrize(
    ("dtype", "use_bfloat16_storage"),
    [
        pytest.param(torch.float32, False, id="fp32"),
        pytest.param(torch.bfloat16, True, id="bf16"),
    ],
)
class WhenMeanSquaredErrorReceivesEachLayoutClass:
    def should_address_both_roles_directly_without_materialization(
        self,
        view_class: TensorViewClass,
        dtype: torch.dtype,
        use_bfloat16_storage: bool,
    ) -> None:
        # Given: rank-three prediction and target in one selected LAYOUT-001 class
        device = require_gpu()
        shape = (2, 3, 5)
        prediction_values, target_values = _values(math.prod(shape))
        prediction = layout_view(
            prediction_values,
            shape,
            view_class,
            dtype=dtype,
            device=device,
        )
        target = layout_view(
            target_values,
            shape,
            view_class,
            dtype=dtype,
            device=device,
        )
        execution_scope = _scope(f"mse_layout_{dtype}_{view_class.value}")
        expected_loss = scalar_forward_reference(
            prediction_values,
            target_values,
            use_bfloat16_storage=use_bfloat16_storage,
        )
        expected_gradient = scalar_backward_reference(
            prediction_values,
            target_values,
            1.25,
            use_bfloat16_storage=use_bfloat16_storage,
        )

        # When: descriptor-derived addressing executes for forward and backward
        forward = mean_squared_error_forward(prediction, target, execution_scope)
        backward = mean_squared_error_backward(
            forward.cache,
            offset_scalar(1.25, device=device),
            execution_scope,
        )

        # Then: both role classes are observed and outputs remain fresh canonical storage
        _assert_loss_within_reduction_envelope(
            float(torch_backend.logical_tensor(forward.loss).item()),
            expected_loss,
            math.prod(shape),
        )
        _assert_gradient_exact(
            torch_backend.logical_tensor(backward.prediction_gradient),
            expected_gradient,
        )
        assert forward.prediction_view_class is view_class
        assert forward.target_view_class is view_class
        assert forward.materialization_record_count == 0
        assert backward.prediction_gradient.view_class is (
            TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        )


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((3,), id="rank_one"),
        pytest.param((1, 1, 1, 1, 1, 1, 1, 3), id="rank_eight"),
    ],
)
class WhenGenericShapeRankBoundsExecute:
    def should_preserve_shape_and_scalar_semantics(self, shape: tuple[int, ...]) -> None:
        # Given: a nonempty generic shape at one admitted rank boundary
        device = require_gpu()
        prediction_values, target_values = _values(math.prod(shape))
        prediction = _contiguous_view(
            prediction_values,
            shape,
            dtype=torch.float32,
            device=device,
        )
        target = _contiguous_view(
            target_values,
            shape,
            dtype=torch.float32,
            device=device,
        )
        execution_scope = _scope(f"mse_rank_{len(shape)}")
        expected_loss = scalar_forward_reference(
            prediction_values, target_values, use_bfloat16_storage=False
        )
        expected_gradient = scalar_backward_reference(
            prediction_values, target_values, 1.0, use_bfloat16_storage=False
        )

        # When: forward and backward address the generic logical shape
        forward = mean_squared_error_forward(prediction, target, execution_scope)
        backward = mean_squared_error_backward(
            forward.cache,
            offset_scalar(1.0, device=device),
            execution_scope,
        )

        # Then: the loss is scalar, the fresh prediction gradient restores shape_S, and both
        # read every element at its LAYOUT-001 address: they match the scalar references
        assert forward.loss.descriptor.shape_dimensions == ()
        assert backward.prediction_gradient.descriptor.shape_dimensions == shape
        _assert_loss_within_reduction_envelope(
            float(torch_backend.logical_tensor(forward.loss).item()),
            expected_loss,
            math.prod(shape),
        )
        _assert_gradient_exact(
            torch_backend.logical_tensor(backward.prediction_gradient),
            expected_gradient,
        )


class WhenStrictMeanSquaredErrorObservesNonfiniteArithmetic:
    @pytest.mark.parametrize(
        ("prediction_values", "target_values"),
        [
            pytest.param([float("nan")], [0.0], id="nonfinite_input"),
            pytest.param([3.4e38], [-3.4e38], id="finite_difference_overflow"),
        ],
    )
    def should_refuse_forward_without_publishing_a_loss(
        self,
        prediction_values: list[float],
        target_values: list[float],
    ) -> None:
        # Given: input or intermediate arithmetic that violates finite execution
        device = require_gpu()
        prediction = _contiguous_view(
            prediction_values,
            (1,),
            dtype=torch.float32,
            device=device,
        )
        target = _contiguous_view(
            target_values,
            (1,),
            dtype=torch.float32,
            device=device,
        )

        # When: private reduction completes its aggregate status check
        error = _capture_kernel_error(
            lambda: mean_squared_error_forward(prediction, target, _scope("mse_nonfinite"))
        )

        # Then: strict execution returns only the typed refusal
        assert error.code is KernelErrorCode.NONFINITE

    def should_refuse_nonfinite_upstream_and_consume_the_claimed_cache(self) -> None:
        # Given: a finite forward result and a nonfinite fp32 scalar upstream gradient
        device = require_gpu()
        prediction = _contiguous_view([1.0], (1,), dtype=torch.float32, device=device)
        target = _contiguous_view([0.0], (1,), dtype=torch.float32, device=device)
        execution_scope = _scope("mse_nonfinite_backward")
        forward = mean_squared_error_forward(prediction, target, execution_scope)
        loss_gradient = offset_scalar(float("inf"), device=device)

        # When: backward reports strict failure and replay attempts the same cache
        strict_error = _capture_kernel_error(
            lambda: mean_squared_error_backward(
                forward.cache,
                loss_gradient,
                execution_scope,
            )
        )
        replay_error = _capture_kernel_error(
            lambda: mean_squared_error_backward(
                forward.cache,
                offset_scalar(1.0, device=device),
                execution_scope,
            )
        )

        # Then: the failed private execution published no gradient and cannot be repeated
        assert strict_error.code is KernelErrorCode.NONFINITE
        assert replay_error.code is KernelErrorCode.STALE_OR_MISSING_CACHE


class WhenTheSameReductionGeometryIsRepeated:
    def should_store_identical_fp32_loss_bits(self) -> None:
        # Given: two equal logical invocations with the same fixed reduction geometry
        device = require_gpu()
        prediction_values, target_values = _values(2051)
        prediction = _contiguous_view(
            prediction_values,
            (2051,),
            dtype=torch.float32,
            device=device,
        )
        target = _contiguous_view(
            target_values,
            (2051,),
            dtype=torch.float32,
            device=device,
        )

        # When: two independent forward invocations execute
        first = mean_squared_error_forward(prediction, target, _scope("mse_repeat_one"))
        second = mean_squared_error_forward(prediction, target, _scope("mse_repeat_two"))

        # Then: scheduling cannot change the stored scalar loss bits
        first_bits = torch_backend.logical_tensor(first.loss).view(torch.uint32).item()
        second_bits = torch_backend.logical_tensor(second.loss).view(torch.uint32).item()
        assert first_bits == second_bits
