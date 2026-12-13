"""Given/When/Then device tests for standalone SiLU and compound Triton SwiGLU."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, TensorViewClass
from kamerton_triton.kernels import (
    DIRECT_EXECUTION,
    KernelError,
    KernelErrorCode,
    KernelExecutionScope,
    silu_backward,
    silu_forward,
    swiglu_backward,
    swiglu_forward,
)
from tests.kernels.activation.activation_test_support import (
    GENERATION,
    assert_within_fp32_engine_envelope,
    canonical_silu_backward,
    canonical_silu_forward,
    canonical_swiglu_backward,
    canonical_swiglu_forward,
)
from tests.kernels.kernel_view_test_support import layout_view, require_gpu

pytestmark = pytest.mark.rocm

_VIEW_CLASSES = tuple(TensorViewClass)


def _scope(name: str) -> KernelExecutionScope:
    return KernelExecutionScope(name, GENERATION)


def _gate_values(element_count: int) -> list[float]:
    stable_extremes = (-100.0, -20.0, -2.0, -0.0, 0.0, 2.0, 20.0, 100.0)
    return [
        stable_extremes[index % len(stable_extremes)]
        if index < len(stable_extremes)
        else ((index % 37) - 18) / 7.0
        for index in range(element_count)
    ]


def _gradient_values(element_count: int) -> list[float]:
    return [((index % 29) - 14) / 9.0 for index in range(element_count)]


def _up_and_gate_values(element_count: int) -> tuple[list[float], list[float]]:
    up = [((index % 41) - 20) / 11.0 for index in range(element_count)]
    gate = [((index % 31) - 15) / 13.0 for index in range(element_count)]
    return up, gate


def _capture_kernel_error(action: Callable[[], object]) -> KernelError:
    try:
        action()
    except KernelError as error:
        return error
    raise AssertionError("expected activation execution to fail")


@pytest.mark.parametrize(
    "width",
    (
        pytest.param(3, id="width_3"),
        pytest.param(65, id="width_65"),
        pytest.param(1031, id="width_1031"),
    ),
)
class WhenAwkwardWidthSiluExecutesOnTriton:
    def should_match_canonical_stable_forward_and_backward(self, width: int) -> None:
        # Given: stable-sigmoid extremes and an awkward tail width in direct strided layouts
        device = require_gpu()
        shape = (2, width)
        element_count = 2 * width
        gate_values = _gate_values(element_count)
        gradient_values = _gradient_values(element_count)
        gate = layout_view(
            gate_values,
            shape,
            TensorViewClass.STRIDED_NONCONTIGUOUS,
            dtype=torch.float32,
            device=device,
        )
        gradient = layout_view(
            gradient_values,
            shape,
            TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET,
            dtype=torch.float32,
            device=device,
        )
        expected_forward = canonical_silu_forward(gate_values, shape)
        expected_backward = canonical_silu_backward(gate_values, gradient_values, shape)
        execution_scope = _scope(f"silu_width_{width}")

        # When: dedicated stable forward and reverse kernels execute
        forward = silu_forward(gate, execution_scope)
        backward = silu_backward(forward.cache, gradient, execution_scope)

        # Then: fp32 results stay within the declared test envelope of canonical f64
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(forward.silu_gate),
            expected_forward,
            4,
        )
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(backward.input_gradient),
            expected_backward,
            8,
        )
        assert torch.isfinite(torch_backend.logical_tensor(forward.silu_gate)).all()
        assert forward.execution_disposition == DIRECT_EXECUTION
        assert forward.materialization_record_count == 0


@pytest.mark.parametrize(
    "view_class",
    (
        pytest.param(TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR, id="contiguous"),
        pytest.param(TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET, id="transposed"),
        pytest.param(TensorViewClass.OFFSET_CONTIGUOUS, id="offset"),
        pytest.param(TensorViewClass.STRIDED_NONCONTIGUOUS, id="strided"),
    ),
)
class WhenGenericShapeSiluReceivesEachLayoutClass:
    def should_address_rank_three_forward_and_backward_directly(
        self,
        view_class: TensorViewClass,
    ) -> None:
        # Given: rank-three shape_S inputs in the selected authenticated layout class
        device = require_gpu()
        shape = (2, 3, 5)
        gate_values = _gate_values(30)
        gradient_values = _gradient_values(30)
        gate = layout_view(
            gate_values,
            shape,
            view_class,
            dtype=torch.float32,
            device=device,
        )
        gradient = layout_view(
            gradient_values,
            shape,
            view_class,
            dtype=torch.float32,
            device=device,
        )
        execution_scope = _scope(f"silu_layout_{view_class.value}")

        # When: descriptor-derived indexing executes without a materialization operation
        forward = silu_forward(gate, execution_scope)
        backward = silu_backward(forward.cache, gradient, execution_scope)

        # Then: both input roles preserve their observed class and outputs are canonical-row-major
        assert forward.gate_projection_view_class is view_class
        assert backward.result_gradient_view_class is view_class
        assert forward.silu_gate.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert (
            backward.input_gradient.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        )


class WhenGenericShapeSiluReachesDescriptorRankBoundaries:
    def should_address_rank_one_and_rank_eight_without_a_shape_special_case(self) -> None:
        # Given: the lowest nonempty rank and the maximum admitted LAYOUT-001 rank
        device = require_gpu()
        shapes = ((7,), (1, 1, 1, 1, 1, 1, 1, 7))

        # When: each shape executes through descriptor-derived direct indexing
        for rank, shape in ((1, shapes[0]), (8, shapes[1])):
            gate_values = _gate_values(7)
            gradient_values = _gradient_values(7)
            contiguous = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
            gate = layout_view(gate_values, shape, contiguous, dtype=torch.float32, device=device)
            gradient = layout_view(
                gradient_values, shape, contiguous, dtype=torch.float32, device=device
            )
            execution_scope = _scope(f"silu_rank_{rank}")
            forward = silu_forward(gate, execution_scope)
            backward = silu_backward(forward.cache, gradient, execution_scope)

            # Then: logical shape and canonical-row-major output guarantees stay exact
            assert forward.silu_gate.descriptor.shape_dimensions == shape
            assert backward.input_gradient.descriptor.shape_dimensions == shape


@pytest.mark.parametrize(
    "width",
    (
        pytest.param(3, id="width_3"),
        pytest.param(65, id="width_65"),
        pytest.param(1031, id="width_1031"),
    ),
)
class WhenAwkwardWidthSwiGluExecutesOnStoredOperands:
    def should_match_canonical_forward_and_both_compound_derivatives(self, width: int) -> None:
        # Given: three differently laid out matrix operands at an awkward intermediate width
        device = require_gpu()
        shape = (3, width)
        element_count = 3 * width
        up_values, gate_values = _up_and_gate_values(element_count)
        gradient_values = _gradient_values(element_count)
        up = layout_view(
            up_values,
            shape,
            TensorViewClass.OFFSET_CONTIGUOUS,
            dtype=torch.float32,
            device=device,
        )
        gate_projection = layout_view(
            gate_values,
            shape,
            TensorViewClass.STRIDED_NONCONTIGUOUS,
            dtype=torch.float32,
            device=device,
        )
        gradient = layout_view(
            gradient_values,
            shape,
            TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET,
            dtype=torch.float32,
            device=device,
        )
        expected_forward = canonical_swiglu_forward(up_values, gate_values, shape)
        expected_up, expected_gate = canonical_swiglu_backward(
            up_values,
            gate_values,
            gradient_values,
            shape,
        )
        execution_scope = _scope(f"swiglu_width_{width}")

        # When: raw-gate compound forward and its direct backward kernel execute
        forward = swiglu_forward(up, gate_projection, execution_scope)
        backward = swiglu_backward(forward.cache, gradient, execution_scope)

        # Then: each compound result matches the corresponding single-store canonical output
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(forward.gated_activation), expected_forward, 1
        )
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(backward.up_projection_gradient), expected_up, 1
        )
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(backward.gate_gradient), expected_gate, 1
        )
        assert forward.up_projection_view_class is TensorViewClass.OFFSET_CONTIGUOUS
        assert forward.gate_projection_view_class is TensorViewClass.STRIDED_NONCONTIGUOUS
        assert (
            backward.result_gradient_view_class
            is TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET
        )


@pytest.mark.parametrize(
    "class_index",
    (
        pytest.param(0, id="up_contiguous"),
        pytest.param(1, id="up_transposed"),
        pytest.param(2, id="up_offset"),
        pytest.param(3, id="up_strided"),
    ),
)
class WhenSwiGluRotatesAllLayoutClassesAcrossEveryInputRole:
    def should_execute_each_role_without_hidden_materialization(self, class_index: int) -> None:
        # Given: a rotation that covers all four classes in each of the three input roles
        device = require_gpu()
        shape = (2, 5)
        up_values, gate_values = _up_and_gate_values(10)
        gradient_values = _gradient_values(10)
        up_class = _VIEW_CLASSES[class_index]
        gate_class = _VIEW_CLASSES[(class_index + 1) % 4]
        gradient_class = _VIEW_CLASSES[(class_index + 2) % 4]
        up = layout_view(up_values, shape, up_class, dtype=torch.float32, device=device)
        gate_projection = layout_view(
            gate_values, shape, gate_class, dtype=torch.float32, device=device
        )
        gradient = layout_view(
            gradient_values, shape, gradient_class, dtype=torch.float32, device=device
        )
        execution_scope = _scope(f"swiglu_layout_{class_index}")

        # When: forward and backward consume the rotated direct descriptors
        forward = swiglu_forward(up, gate_projection, execution_scope)
        backward = swiglu_backward(forward.cache, gradient, execution_scope)

        # Then: route observations retain every role class and report zero materializations
        assert forward.up_projection_view_class is up_class
        assert forward.gate_projection_view_class is gate_class
        assert backward.result_gradient_view_class is gradient_class
        assert forward.materialization_record_count == 0
        assert backward.materialization_record_count == 0


class WhenBfloat16CompoundActivationHasOneStore:
    def should_distinguish_single_store_from_a_rounded_silu_handoff(self) -> None:
        # Given: bf16 operands separating ARCH-001 compound output from a SiLU handoff
        device = require_gpu()
        contiguous = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        gate = layout_view([-8.0], (1, 1), contiguous, dtype=torch.bfloat16, device=device)
        up = layout_view([-7.9375], (1, 1), contiguous, dtype=torch.bfloat16, device=device)
        gradient = layout_view([-7.0], (1, 1), contiguous, dtype=torch.bfloat16, device=device)
        execution_scope = _scope("bf16_store_chain")

        # When: standalone SiLU and raw-gate compound SwiGLU run independently
        silu = silu_forward(gate, execution_scope)
        swiglu = swiglu_forward(up, gate, execution_scope)
        gradients = swiglu_backward(swiglu.cache, gradient, execution_scope)

        # Then: each public output stores once without narrowing either internal SiLU value
        assert torch_backend.logical_tensor(silu.silu_gate).view(torch.uint16).item() == 0xBB30
        forward_product_code = (
            torch_backend.logical_tensor(swiglu.gated_activation).view(torch.uint16).item()
        )
        assert forward_product_code == 0x3CAE
        assert (
            torch_backend.logical_tensor(gradients.up_projection_gradient).view(torch.uint16).item()
            == 0x3C9A
        )
        backward_product_code = (
            torch_backend.logical_tensor(gradients.gate_gradient).view(torch.uint16).item()
        )
        assert backward_product_code == 0xBE06
        # Derived from the same rounded-in operands: extra SiLU/SiLU-gradient bf16 stores yield
        # adjacent codes 0x3caf/0xbe05. The approved logical-output boundary forbids both stores.
        assert forward_product_code != 0x3CAF
        assert backward_product_code != 0xBE05
        assert gradients.gate_gradient.descriptor.element_dtype is ElementDataType.BF16


class WhenStrictActivationExecutionSeesAdversarialArithmetic:
    def should_repeat_the_same_fixed_silu_route_exactly(self) -> None:
        # Given: one awkward fp32 input used by two independent invocation authorities
        device = require_gpu()
        values = _gate_values(130)
        contiguous = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        gate = layout_view(values, (2, 65), contiguous, dtype=torch.float32, device=device)

        # When: identical dedicated forward routes execute twice
        first = silu_forward(gate, _scope("repeat_first")).silu_gate
        second = silu_forward(gate, _scope("repeat_second")).silu_gate

        # Then: strict pointwise execution reproduces its exact fp32 payloads
        assert torch.equal(
            torch_backend.logical_tensor(first).view(torch.uint32),
            torch_backend.logical_tensor(second).view(torch.uint32),
        )

    def should_refuse_finite_inputs_whose_swiglu_product_overflows(self) -> None:
        # Given: finite fp32 operands whose declared multiplication produces infinity
        device = require_gpu()
        contiguous = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        maximum = torch.finfo(torch.float32).max
        up = layout_view([maximum], (1, 1), contiguous, dtype=torch.float32, device=device)
        gate_projection = layout_view([2.0], (1, 1), contiguous, dtype=torch.float32, device=device)

        # When: the private fp32 product crosses the nonfinite barrier
        error = _capture_kernel_error(
            lambda: swiglu_forward(up, gate_projection, _scope("overflow"))
        )

        # Then: the operation refuses before publishing its stored activation
        assert error.code is KernelErrorCode.NONFINITE
