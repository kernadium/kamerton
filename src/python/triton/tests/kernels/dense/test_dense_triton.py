"""Given/When/Then executable-device tests for project-owned Triton dense kernels."""

from __future__ import annotations

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewClass
from kamerton_triton.kernels import DIRECT_EXECUTION, dense_backward, dense_forward
from tests.kernels.dense.dense_test_support import (
    canonical_bfloat16_parameter_gradients,
    reference_backward,
    reference_forward,
)
from tests.kernels.kernel_view_test_support import rank_one_view, rank_two_view, require_gpu

pytestmark = pytest.mark.rocm

_INPUT_VALUES = [[1.0, 2.0], [3.0, 4.0]]
_WEIGHT_VALUES = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
_BIAS_VALUES = [0.5, -1.0, 2.0]
_GRADIENT_VALUES = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
# bf16 codes of 2b bf16 apply02 output element [0,1]:
# final_normalized row 0 and the compute copy of output_projection.weight row 1, from the
# provisional golden. A stored pre-bias product
# 0x3f31 plus bias 0xbc24 gives 0x3f2e; the single store gives the golden 0x3f2f.
_GOLDEN_INPUT_ROW = (
    "3f583fdc4001bf2bbfa7bf08bf30bf28bf233f703f90c005bfc13f9bbe07c00ebf6fbd783d823f8abe633e28"
    "bfecbeeabfccbe083f16bdf43e683e053d85be79bd6bbf23bf483f973eb440053f24bf5a3fab3f05be833f10"
    "3f6ebfa53e7a3f623cb4be69bfc1bff53f2c3d6b3f57bf8ebf90bf82bfc7bf033f5fbef93d923f01"
)
_GOLDEN_WEIGHT_ROW = (
    "3d91beba3e1ebe3abe2cbe083e12bdd4bdb9be13bcb6bdecbda6bda3be24bca9bd833b19bd663d5b3d663dc6"
    "3cfebded3d51be0a3db2be423d083d15be113e1c3e66bd0abdd93d46be023e383bb53d82be0fbd313d97bb82"
    "be21bdacbd113d523d34bdd9bdbcbd89be443c43bdb53bfa3da83cc3bcbebd7a3c9dbd4a3d38bd46"
)


def _bfloat16(value: float) -> float:
    return float(torch.tensor(value, dtype=torch.float32).to(torch.bfloat16).item())


def _bfloat16_values(hex_codes: str) -> list[float]:
    codes = [int(hex_codes[index : index + 4], 16) for index in range(0, len(hex_codes), 4)]
    return [float(value) for value in torch.tensor(codes, dtype=torch.uint16).view(torch.bfloat16)]


def _input_and_weight(
    role: str,
    view_class: TensorViewClass,
    device: torch.device,
) -> tuple[TensorView, TensorView]:
    contiguous = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
    input_view = rank_two_view(
        [value for row in _INPUT_VALUES for value in row],
        (2, 2),
        view_class if role == "input" else contiguous,
        dtype=torch.float32,
        device=device,
    )
    weight = rank_two_view(
        [value for row in _WEIGHT_VALUES for value in row],
        (3, 2),
        view_class if role == "weight" else contiguous,
        dtype=torch.float32,
        device=device,
    )
    return input_view, weight


def _forward_views(
    role: str,
    view_class: TensorViewClass,
    device: torch.device,
) -> tuple[TensorView, TensorView, TensorView]:
    contiguous = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
    input_view, weight = _input_and_weight(role, view_class, device)
    bias = rank_one_view(
        _BIAS_VALUES,
        view_class if role == "bias" else contiguous,
        dtype=torch.float32,
        device=device,
    )
    return input_view, weight, bias


def _backward_views(
    role: str,
    view_class: TensorViewClass,
    device: torch.device,
) -> tuple[TensorView, TensorView, TensorView]:
    contiguous = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
    input_view, weight = _input_and_weight(role, view_class, device)
    result_gradient = rank_two_view(
        [value for row in _GRADIENT_VALUES for value in row],
        (2, 3),
        view_class if role == "result_gradient" else contiguous,
        dtype=torch.float32,
        device=device,
    )
    return input_view, weight, result_gradient


class WhenDenseForwardExecutesOnTriton:
    @pytest.mark.parametrize(
        ("role", "view_class"),
        [
            pytest.param(
                "input",
                TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
                id="input_contiguous_zero_offset_row_major",
            ),
            pytest.param(
                "input",
                TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET,
                id="input_transposed_or_permuted_zero_offset",
            ),
            pytest.param(
                "input",
                TensorViewClass.OFFSET_CONTIGUOUS,
                id="input_offset_contiguous",
            ),
            pytest.param(
                "input",
                TensorViewClass.STRIDED_NONCONTIGUOUS,
                id="input_strided_noncontiguous",
            ),
            pytest.param(
                "weight",
                TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
                id="weight_contiguous_zero_offset_row_major",
            ),
            pytest.param(
                "weight",
                TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET,
                id="weight_transposed_or_permuted_zero_offset",
            ),
            pytest.param(
                "weight",
                TensorViewClass.OFFSET_CONTIGUOUS,
                id="weight_offset_contiguous",
            ),
            pytest.param(
                "weight",
                TensorViewClass.STRIDED_NONCONTIGUOUS,
                id="weight_strided_noncontiguous",
            ),
            pytest.param(
                "bias",
                TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
                id="bias_contiguous_zero_offset_row_major",
            ),
            pytest.param(
                "bias",
                TensorViewClass.OFFSET_CONTIGUOUS,
                id="bias_offset_contiguous",
            ),
            pytest.param(
                "bias",
                TensorViewClass.STRIDED_NONCONTIGUOUS,
                id="bias_strided_noncontiguous",
            ),
        ],
    )
    def should_match_the_cpu_reference_when_each_layout_class_occupies_each_role(
        self,
        role: str,
        view_class: TensorViewClass,
    ) -> None:
        # Given: one selected direct layout and independently evaluated scalar CPU reference values
        device = require_gpu()
        input_view, weight, bias = _forward_views(role, view_class, device)
        expected = reference_forward(_INPUT_VALUES, _WEIGHT_VALUES, _BIAS_VALUES)

        # When: dense forward executes through its one project-owned Triton operation store
        result = dense_forward(input_view, weight, bias)

        # Then: the reference, route observations, output layout, and fresh ownership all match
        assert torch_backend.logical_tensor(result.result).tolist() == expected
        observed_classes = {
            "input": result.input_view_class,
            "weight": result.weight_view_class,
            "bias": result.bias_view_class,
        }
        assert observed_classes[role] is view_class
        assert result.execution_disposition == DIRECT_EXECUTION
        assert result.materialization_record_count == 0
        assert result.result.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert result.result.descriptor.storage_identity not in {
            input_view.descriptor.storage_identity,
            weight.descriptor.storage_identity,
            bias.descriptor.storage_identity,
        }

    @pytest.mark.parametrize(
        ("input_codes", "weight_codes", "bias_code", "single_store_code"),
        [
            pytest.param("3e07", "3e4d", "3e8f", 0x3E9D, id="exact_tie_after_a_pre_bias_store"),
            pytest.param(
                _GOLDEN_INPUT_ROW,
                _GOLDEN_WEIGHT_ROW,
                "bc24",
                0x3F2F,
                id="golden_2b_apply02_output_element_0_1",
            ),
        ],
    )
    def should_add_the_bias_before_the_single_bfloat16_store(
        self, input_codes: str, weight_codes: str, bias_code: str, single_store_code: int
    ) -> None:
        # Given: bf16 operands whose pre-bias product, if stored first, moves the biased sum's code
        device = require_gpu()
        contiguous = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        inputs, weights = _bfloat16_values(input_codes), _bfloat16_values(weight_codes)
        input_view = rank_two_view(
            inputs, (1, len(inputs)), contiguous, dtype=torch.bfloat16, device=device
        )
        weight = rank_two_view(
            weights, (1, len(weights)), contiguous, dtype=torch.bfloat16, device=device
        )
        bias = rank_one_view(
            _bfloat16_values(bias_code), contiguous, dtype=torch.bfloat16, device=device
        )

        # When: the biased output head evaluates (NUMERICS-001 biased_output_head)
        result = dense_forward(input_view, weight, bias).result

        # Then: one store after the bias; a stored pre-bias product gave 0x3e9c and 0x3f2e
        assert torch_backend.logical_tensor(result).view(torch.uint16).item() == single_store_code

    def should_repeat_exactly_when_strict_inputs_and_launch_shape_are_unchanged(self) -> None:
        # Given: one fixed fp32 input set and one exact executable device
        device = require_gpu()
        input_view, weight, bias = _forward_views(
            "input",
            TensorViewClass.STRIDED_NONCONTIGUOUS,
            device,
        )

        # When: the identical direct route executes twice
        first = dense_forward(input_view, weight, bias).result
        second = dense_forward(input_view, weight, bias).result

        # Then: scheduling cannot alter the logical reduction order or result bits
        assert torch.equal(
            torch_backend.logical_tensor(first).view(torch.uint32),
            torch_backend.logical_tensor(second).view(torch.uint32),
        )


class WhenDenseBackwardExecutesOnTriton:
    @pytest.mark.parametrize(
        ("role", "view_class"),
        [
            pytest.param(
                "input",
                TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
                id="input_contiguous_zero_offset_row_major",
            ),
            pytest.param(
                "input",
                TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET,
                id="input_transposed_or_permuted_zero_offset",
            ),
            pytest.param(
                "input",
                TensorViewClass.OFFSET_CONTIGUOUS,
                id="input_offset_contiguous",
            ),
            pytest.param(
                "input",
                TensorViewClass.STRIDED_NONCONTIGUOUS,
                id="input_strided_noncontiguous",
            ),
            pytest.param(
                "weight",
                TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
                id="weight_contiguous_zero_offset_row_major",
            ),
            pytest.param(
                "weight",
                TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET,
                id="weight_transposed_or_permuted_zero_offset",
            ),
            pytest.param(
                "weight",
                TensorViewClass.OFFSET_CONTIGUOUS,
                id="weight_offset_contiguous",
            ),
            pytest.param(
                "weight",
                TensorViewClass.STRIDED_NONCONTIGUOUS,
                id="weight_strided_noncontiguous",
            ),
            pytest.param(
                "result_gradient",
                TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR,
                id="result_gradient_contiguous_zero_offset_row_major",
            ),
            pytest.param(
                "result_gradient",
                TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET,
                id="result_gradient_transposed_or_permuted_zero_offset",
            ),
            pytest.param(
                "result_gradient",
                TensorViewClass.OFFSET_CONTIGUOUS,
                id="result_gradient_offset_contiguous",
            ),
            pytest.param(
                "result_gradient",
                TensorViewClass.STRIDED_NONCONTIGUOUS,
                id="result_gradient_strided_noncontiguous",
            ),
        ],
    )
    def should_match_all_cpu_reference_gradients_when_each_layout_class_occupies_each_role(
        self,
        role: str,
        view_class: TensorViewClass,
    ) -> None:
        # Given: one selected direct layout and three independently evaluated CPU derivatives
        device = require_gpu()
        input_view, weight, result_gradient = _backward_views(role, view_class, device)
        expected_input, expected_weight, expected_bias = reference_backward(
            _INPUT_VALUES,
            _WEIGHT_VALUES,
            _GRADIENT_VALUES,
        )

        # When: all three project-owned Triton backward reductions execute
        result = dense_backward(input_view, weight, result_gradient)

        # Then: values, layout observation, output storage, and three-way ownership are exact
        assert torch_backend.logical_tensor(result.input_gradient).tolist() == expected_input
        assert torch_backend.logical_tensor(result.weight_gradient).tolist() == expected_weight
        assert torch_backend.logical_tensor(result.bias_gradient).tolist() == expected_bias
        observed_classes = {
            "input": result.input_view_class,
            "weight": result.weight_view_class,
            "result_gradient": result.result_gradient_view_class,
        }
        assert observed_classes[role] is view_class
        assert result.input_gradient.descriptor.element_dtype is ElementDataType.FP32
        assert result.weight_gradient.descriptor.element_dtype is ElementDataType.FP32
        assert result.bias_gradient.descriptor.element_dtype is ElementDataType.FP32
        identities = {
            input_view.descriptor.storage_identity,
            weight.descriptor.storage_identity,
            result_gradient.descriptor.storage_identity,
            result.input_gradient.descriptor.storage_identity,
            result.weight_gradient.descriptor.storage_identity,
            result.bias_gradient.descriptor.storage_identity,
        }
        assert len(identities) == 6

    def should_store_parameter_gradients_in_fp32_when_compute_storage_is_bfloat16(self) -> None:
        # Given: retained bf16 inputs whose fp32 parameter sums discriminate per-add bf16 rounding
        device = require_gpu()
        contiguous = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        input_values = [2.3125, -1.4296875, -0.859375]
        gradient_values = [-0.12060546875, -0.2392578125, 0.111328125]
        expected = canonical_bfloat16_parameter_gradients(
            [[value] for value in input_values],
            [[1.0]],
            [[value] for value in gradient_values],
        )
        per_add_bfloat16 = 0.0
        for gradient_value, input_value in zip(gradient_values, input_values, strict=True):
            per_add_bfloat16 = _bfloat16(per_add_bfloat16 + gradient_value * input_value)
        input_view = rank_two_view(
            input_values, (3, 1), contiguous, dtype=torch.bfloat16, device=device
        )
        weight = rank_two_view([1.0], (1, 1), contiguous, dtype=torch.bfloat16, device=device)
        result_gradient = rank_two_view(
            gradient_values, (3, 1), contiguous, dtype=torch.bfloat16, device=device
        )

        # When: dense backward accumulates in fp32 and performs mixed declared stores
        result = dense_backward(input_view, weight, result_gradient)

        # Then: input gradients remain bf16 while parameter gradients are fp32 within TOL-001's
        # accumulation limits, which still reject a sum rounded to bf16 after every addition
        assert result.input_gradient.descriptor.element_dtype is ElementDataType.BF16
        assert result.weight_gradient.descriptor.element_dtype is ElementDataType.FP32
        assert result.bias_gradient.descriptor.element_dtype is ElementDataType.FP32
        weight_gradient = torch_backend.logical_tensor(result.weight_gradient).tolist()
        bias_gradient = torch_backend.logical_tensor(result.bias_gradient).tolist()
        assert expected["weight_gradient"].diagnostic(weight_gradient).passed
        assert expected["bias_gradient"].diagnostic(bias_gradient).passed
        assert not expected["weight_gradient"].diagnostic([[per_add_bfloat16]]).passed
