"""Given/When/Then executable-device tests for Triton matrix multiplication."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import TensorView, TensorViewClass
from kamerton_triton.kernels import (
    DIRECT_EXECUTION,
    KernelError,
    KernelErrorCode,
    MatrixMultiplicationResult,
    matrix_multiplication,
)
from tests.kernels.kernel_view_test_support import (
    every_view_class,
    logical_bits,
    rank_two_view,
    require_gpu,
)
from tests.kernels.matrix_multiplication.matrix_multiplication_test_support import canonical_product

pytestmark = pytest.mark.rocm

_VIEW_CLASSES = tuple(TensorViewClass)
_CONTIGUOUS = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR


def _capture_kernel_error(action: Callable[[], object]) -> KernelError:
    try:
        action()
    except KernelError as error:
        return error
    raise AssertionError("expected matrix-multiplication execution to fail")


def _fp32_values(bits: list[int]) -> list[float]:
    tensor = torch.tensor(bits, dtype=torch.uint32).view(torch.float32)
    return [float(value) for value in tensor.tolist()]


def _bf16_values(bits: list[int]) -> list[float]:
    tensor = torch.tensor(bits, dtype=torch.uint16).view(torch.bfloat16)
    return [float(value) for value in tensor.to(torch.float32).tolist()]


def _strict_pair(case: str, device: torch.device) -> tuple[TensorView, TensorView]:
    dtype = torch.bfloat16 if case == "bf16_store_overflow" else torch.float32
    if case == "nonfinite_operand":
        left_values = [1.0, float("nan")]
        right_values = [2.0, 3.0]
    elif case == "finite_accumulation_overflow":
        left_values = [torch.finfo(torch.float32).max, 1.0]
        right_values = [2.0, 1.0]
    else:
        left_values = [*_bf16_values([0x7F7F]), float(2**119)]
        right_values = [1.0, 1.0]
    return (
        rank_two_view(
            left_values,
            (1, 2),
            TensorViewClass.STRIDED_NONCONTIGUOUS,
            dtype=dtype,
            device=device,
        ),
        rank_two_view(
            right_values,
            (2, 1),
            TensorViewClass.OFFSET_CONTIGUOUS,
            dtype=dtype,
            device=device,
        ),
    )


@pytest.mark.parametrize(
    "role",
    (
        pytest.param("left", id="left"),
        pytest.param("right", id="right"),
    ),
)
@every_view_class
@pytest.mark.parametrize(
    "dtype",
    (pytest.param(torch.float32, id="fp32"), pytest.param(torch.bfloat16, id="bf16")),
)
class WhenEveryMatrixLayoutAndComputeRouteExecutesOnTriton:
    def should_match_exact_integer_reference_without_materialization(
        self,
        role: str,
        view_class: TensorViewClass,
        dtype: torch.dtype,
    ) -> None:
        # Given: one selected direct layout in one role with exact small operands
        device = require_gpu()
        left = rank_two_view(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            (2, 3),
            view_class if role == "left" else _CONTIGUOUS,
            dtype=dtype,
            device=device,
        )
        right = rank_two_view(
            [7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            (3, 2),
            view_class if role == "right" else _CONTIGUOUS,
            dtype=dtype,
            device=device,
        )
        left_bits = logical_bits(left)
        right_bits = logical_bits(right)

        # When: the shared product kernel traverses both descriptors directly
        execution = matrix_multiplication(left, right)

        # Then: exact result, route facts, borrowed inputs, and fresh ownership agree
        assert torch_backend.logical_tensor(execution.result).tolist() == [
            [58.0, 64.0],
            [139.0, 154.0],
        ]
        assert logical_bits(left) == left_bits
        assert logical_bits(right) == right_bits
        assert execution.left_view_class is left.view_class
        assert execution.right_view_class is right.view_class
        assert execution.execution_disposition == DIRECT_EXECUTION
        assert execution.materialization_record_count == 0
        assert execution.result.view_class is _CONTIGUOUS
        assert execution.result.descriptor.storage_identity not in {
            left.descriptor.storage_identity,
            right.descriptor.storage_identity,
        }


@pytest.mark.parametrize(
    ("dtype", "use_bfloat16_storage"),
    [
        pytest.param(torch.float32, False, id="fp32"),
        pytest.param(torch.bfloat16, True, id="bf16"),
    ],
)
class WhenAnAwkwardMatrixReductionExecutesOnTriton:
    def should_agree_with_the_canonical_product_within_tol001(
        self,
        dtype: torch.dtype,
        use_bfloat16_storage: bool,
    ) -> None:
        # Given: a [3,17] x [17,5] tail geometry with exactly representable integers
        device = require_gpu()
        left_values = [
            [float(((row * 7 + shared) % 5) - 2) for shared in range(17)] for row in range(3)
        ]
        right_values = [
            [float(((shared * 3 + column) % 5) - 2) for column in range(5)] for shared in range(17)
        ]
        product = canonical_product(
            left_values,
            right_values,
            use_bfloat16_storage=use_bfloat16_storage,
        )
        without_tail = [
            [
                sum(left_row[shared] * right_values[shared][column] for shared in range(16))
                for column in range(5)
            ]
            for left_row in left_values
        ]
        left = rank_two_view(
            [value for row in left_values for value in row],
            (3, 17),
            TensorViewClass.STRIDED_NONCONTIGUOUS,
            dtype=dtype,
            device=device,
        )
        right = rank_two_view(
            [value for row in right_values for value in row],
            (17, 5),
            TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET,
            dtype=dtype,
            device=device,
        )

        # When: each output program reduces its complete shared index
        execution = matrix_multiplication(left, right)

        # Then: TOL-001's accumulation limits for this product hold, and still reject the product
        # without its last shared index
        assert product.diagnostic(torch_backend.logical_tensor(execution.result).tolist()).passed
        assert not product.diagnostic(without_tail).passed


class WhenMatrixMultiplicationRetainsItsOperationStoreSemantics:
    def should_round_only_the_completed_bfloat16_dot_product(self) -> None:
        # Given: a discriminator separating fp32 accumulation from per-add bf16 stores
        device = require_gpu()
        left = rank_two_view(
            _bf16_values([0xBDF7, 0xBE75, 0x3DE4]),
            (1, 3),
            TensorViewClass.STRIDED_NONCONTIGUOUS,
            dtype=torch.bfloat16,
            device=device,
        )
        right = rank_two_view(
            _bf16_values([0x4014, 0xBFB7, 0xBF5C]),
            (3, 1),
            TensorViewClass.OFFSET_CONTIGUOUS,
            dtype=torch.bfloat16,
            device=device,
        )

        # When: all products accumulate before the sole result store
        execution = matrix_multiplication(left, right)

        # Then: the retained final-store discriminator is exact
        assert logical_bits(execution.result) == [0xBD05]

    def should_visit_shared_indices_in_the_retained_ascending_order(self) -> None:
        # Given: four finite fp32 products whose reverse sum differs by one code point
        device = require_gpu()
        left = rank_two_view(
            _fp32_values([0xBEDC6873, 0x3D526F1F, 0xBDF55AE6, 0x3EBB25A9]),
            (1, 4),
            TensorViewClass.OFFSET_CONTIGUOUS,
            dtype=torch.float32,
            device=device,
        )
        right = rank_two_view(
            _fp32_values([0xBF0FD694, 0x41255AB0, 0x3D551283, 0x3F691DF6]),
            (4, 1),
            TensorViewClass.STRIDED_NONCONTIGUOUS,
            dtype=torch.float32,
            device=device,
        )

        # When: the fp32 rank-one reduction executes in shared-index order
        execution = matrix_multiplication(left, right)

        # Then: ascending order yields the retained route's exact fp32 result
        assert logical_bits(execution.result) == [0x3F8CBA70]

    def should_repeat_identical_result_bits_for_one_strict_route(self) -> None:
        # Given: one fixed noncanonical operand pair and launch shape
        device = require_gpu()
        left = rank_two_view(
            [1.25, -2.5, 3.75, 4.5, -5.25, 6.0],
            (2, 3),
            TensorViewClass.STRIDED_NONCONTIGUOUS,
            dtype=torch.float32,
            device=device,
        )
        right = rank_two_view(
            [0.5, -1.0, 1.5, 2.0, -2.5, 3.0],
            (3, 2),
            TensorViewClass.OFFSET_CONTIGUOUS,
            dtype=torch.float32,
            device=device,
        )

        # When: identical direct execution is repeated
        first = matrix_multiplication(left, right).result
        second = matrix_multiplication(left, right).result

        # Then: strict scheduling cannot change result bits
        assert logical_bits(first) == logical_bits(second)


@pytest.mark.parametrize(
    "case",
    (
        pytest.param("nonfinite_operand", id="nonfinite_operand"),
        pytest.param("finite_accumulation_overflow", id="finite_accumulation_overflow"),
        pytest.param("bf16_store_overflow", id="bf16_store_overflow"),
    ),
)
class WhenMatrixMultiplicationFailsStrictlyOnTriton:
    def should_publish_no_partial_result_and_preserve_borrowed_operands(
        self,
        case: str,
    ) -> None:
        # Given: a late invalid input, fp32 reduction, or bf16 destination store
        device = require_gpu()
        left, right = _strict_pair(case, device)
        left_bits = logical_bits(left)
        right_bits = logical_bits(right)
        exposed: MatrixMultiplicationResult | None = None

        # When: private execution reaches the aggregate strict barrier
        def multiply() -> None:
            nonlocal exposed
            exposed = matrix_multiplication(left, right)

        error = _capture_kernel_error(multiply)

        # Then: only the typed refusal escapes and both inputs remain unchanged
        assert error.code is KernelErrorCode.NONFINITE
        assert exposed is None
        assert logical_bits(left) == left_bits
        assert logical_bits(right) == right_bits


class WhenMatrixMultiplicationReceivesAliasedOrSubnormalOperands:
    def should_allocate_fresh_output_when_both_operands_are_the_same_view(self) -> None:
        # Given: one square offset view used for both borrowed roles
        device = require_gpu()
        operand = rank_two_view(
            [1.0, 2.0, 3.0, 4.0],
            (2, 2),
            TensorViewClass.OFFSET_CONTIGUOUS,
            dtype=torch.float32,
            device=device,
        )

        # When: the aliased input pair is multiplied into ordinary output
        execution = matrix_multiplication(operand, operand)

        # Then: the square is exact and output storage remains independent
        assert torch_backend.logical_tensor(execution.result).tolist() == [
            [7.0, 10.0],
            [15.0, 22.0],
        ]
        assert execution.result.descriptor.storage_identity != operand.descriptor.storage_identity

    @pytest.mark.parametrize(
        ("dtype", "minimum_subnormal"),
        [
            pytest.param(torch.float32, 2**-149, id="fp32"),
            pytest.param(
                torch.bfloat16,
                2**-133,
                id="bf16",
                marks=pytest.mark.xfail(
                    strict=True,
                    reason=(
                        "On this GPU route, the smallest positive BF16 value multiplied "
                        "by one gives zero. This check expects the input value to survive."
                    ),
                ),
            ),
        ],
    )
    def should_preserve_one_finite_subnormal_product(
        self,
        dtype: torch.dtype,
        minimum_subnormal: float,
    ) -> None:
        # Given: the minimum finite subnormal multiplied by exact one
        device = require_gpu()
        left = rank_two_view(
            [minimum_subnormal],
            (1, 1),
            _CONTIGUOUS,
            dtype=dtype,
            device=device,
        )
        right = rank_two_view(
            [1.0],
            (1, 1),
            _CONTIGUOUS,
            dtype=dtype,
            device=device,
        )

        # When: the strict route loads, accumulates, and stores the product
        execution = matrix_multiplication(left, right)

        # Then: finite subnormal semantics are preserved rather than silently flushed
        assert float(torch_backend.logical_tensor(execution.result).item()) == minimum_subnormal
