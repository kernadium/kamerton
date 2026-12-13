"""Given/When/Then executable-device tests for Triton dtype conversion."""

from __future__ import annotations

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
    DTypeConversionResult,
    KernelError,
    KernelErrorCode,
    dtype_conversion,
)
from tests.kernels.dtype_conversion.dtype_conversion_test_support import (
    contiguous_view,
    expected_bits,
)
from tests.kernels.kernel_view_test_support import layout_view, logical_bits, require_gpu

pytestmark = pytest.mark.rocm

_VIEW_CLASSES = tuple(TensorViewClass)
_ROUTES = (
    (torch.float32, ElementDataType.FP32, False),
    (torch.float32, ElementDataType.BF16, True),
    (torch.bfloat16, ElementDataType.BF16, True),
    (torch.bfloat16, ElementDataType.FP32, False),
)


def _expected_route_bits(
    values: list[float], source_dtype: torch.dtype, destination_is_bfloat16: bool
) -> list[int]:
    if source_dtype is torch.bfloat16:
        rounded_source = expected_bits(values, destination_is_bfloat16=True)
        return (
            rounded_source if destination_is_bfloat16 else [bits << 16 for bits in rounded_source]
        )
    return expected_bits(values, destination_is_bfloat16=destination_is_bfloat16)


def _capture_kernel_error(action: Callable[[], object]) -> KernelError:
    try:
        action()
    except KernelError as error:
        return error
    raise AssertionError("expected dtype-conversion execution to fail")


def _view_from_bits(
    bits: list[int],
    *,
    unsigned_dtype: torch.dtype,
    value_dtype: torch.dtype,
    device: torch.device,
) -> TensorView:
    tensor = torch.tensor(bits, dtype=unsigned_dtype, device=device).view(value_dtype)
    return torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(1),
    )


@pytest.mark.parametrize(
    "view_class",
    _VIEW_CLASSES,
    ids=[
        "contiguous_zero_offset_row_major",
        "transposed_or_permuted_zero_offset",
        "offset_contiguous",
        "strided_noncontiguous",
    ],
)
@pytest.mark.parametrize(
    ("source_dtype", "destination_dtype", "destination_is_bfloat16"),
    _ROUTES,
    ids=["fp32_to_fp32", "fp32_to_bf16", "bf16_to_bf16", "bf16_to_fp32"],
)
class WhenEveryDTypeConversionLayoutAndRouteExecutesOnTriton:
    def should_match_independent_bits_and_preserve_fresh_ownership(
        self,
        view_class: TensorViewClass,
        source_dtype: torch.dtype,
        destination_dtype: ElementDataType,
        destination_is_bfloat16: bool,
    ) -> None:
        # Given: one rank-three source in a selected class and retained typed route
        device = require_gpu()
        shape = (2, 3, 5)
        values = [((index * 17) % 41 - 20) / 13.0 for index in range(30)]
        source = layout_view(
            values,
            shape,
            view_class,
            dtype=source_dtype,
            device=device,
        )
        source_bits = logical_bits(source)
        reference = _expected_route_bits(values, source_dtype, destination_is_bfloat16)

        # When: project-owned logical addressing and the declared store execute
        converted = dtype_conversion(source, destination_dtype)

        # Then: exact scalar-reference bits, unchanged input, and direct ownership hold
        assert logical_bits(converted.result) == reference
        assert logical_bits(source) == source_bits
        assert converted.result.descriptor.storage_identity != source.descriptor.storage_identity
        assert converted.result.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert converted.source_view_class is view_class
        assert converted.execution_disposition == DIRECT_EXECUTION
        assert converted.materialization_record_count == 0


@pytest.mark.parametrize(
    ("source_dtype", "destination_dtype", "destination_is_bfloat16"),
    _ROUTES,
    ids=["fp32_to_fp32", "fp32_to_bf16", "bf16_to_bf16", "bf16_to_fp32"],
)
class WhenAnAwkwardDTypeConversionTailExecutes:
    def should_match_every_operation_store_bit(
        self,
        source_dtype: torch.dtype,
        destination_dtype: ElementDataType,
        destination_is_bfloat16: bool,
    ) -> None:
        # Given: 1,031 elements crossing a complete 1,024-element block and short tail
        device = require_gpu()
        values = [((index * 29) % 71 - 35) / 19.0 for index in range(1031)]
        source = contiguous_view(
            values,
            (1031,),
            dtype=source_dtype,
            device=device,
        )
        reference = _expected_route_bits(values, source_dtype, destination_is_bfloat16)

        # When: the fixed pointwise grid performs the explicit conversion
        converted = dtype_conversion(source, destination_dtype)

        # Then: masks and destination stores preserve every logical element exactly
        assert logical_bits(converted.result) == reference


@pytest.mark.parametrize(
    ("shape", "values"),
    [
        pytest.param((), 1.00390625, id="rank_zero"),
        pytest.param(
            (1, 1, 1, 1, 1, 1, 1, 3),
            [1.00390625, -2.25, 3.5],
            id="rank_eight",
        ),
    ],
)
class WhenGenericDTypeConversionRankBoundsExecute:
    def should_preserve_shape_and_explicit_bfloat16_store(
        self,
        shape: tuple[int, ...],
        values: float | list[float],
    ) -> None:
        # Given: a source at one admitted generic-rank boundary
        device = require_gpu()
        source = contiguous_view(values, shape, device=device)
        reference_values = values if isinstance(values, list) else [values]

        # When: rank-specialized logical addressing converts into fresh bf16 storage
        converted = dtype_conversion(source, ElementDataType.BF16)

        # Then: rank, shape, and independent store bits survive the generic route
        assert converted.result.descriptor.shape_dimensions == shape
        assert logical_bits(converted.result) == expected_bits(
            reference_values,
            destination_is_bfloat16=True,
        )


class WhenRankZeroDTypeConversionExecutesOnTriton:
    def should_broadcast_the_scalar_address_across_the_masked_program(self) -> None:
        # Given: an exact rank-zero signed-zero source and a block-sized launch
        device = require_gpu()
        source = contiguous_view(-0.0, (), device=device)

        # When: logical addressing loads the scalar through the vector program mask
        converted = dtype_conversion(source, ElementDataType.FP32)

        # Then: the scalar address compiles as a block and its exact bit is retained
        assert converted.result.descriptor.shape_dimensions == ()
        assert logical_bits(converted.result) == [0x80000000]


class WhenDTypeConversionPerformsExactStores:
    def should_widen_bfloat16_edge_bits_exactly_without_narrowing_the_gradient_operand(
        self,
    ) -> None:
        # Given: exact BF16 zeros, subnormals, a normal value, and maximum finite storage
        bits = [0x0000, 0x8000, 0x0001, 0x8001, 0x3F81, 0x7F7F]
        source = _view_from_bits(
            bits,
            unsigned_dtype=torch.uint16,
            value_dtype=torch.bfloat16,
            device=require_gpu(),
        )

        # When: the existing conversion operation widens a weight-gradient operand to FP32
        converted = dtype_conversion(source, ElementDataType.FP32)

        # Then: every original sign and significand bit is preserved in fresh storage
        assert logical_bits(converted.result) == [value << 16 for value in bits]
        assert converted.result.descriptor.storage_identity != source.descriptor.storage_identity

    def should_round_binary32_to_bfloat16_with_round_to_nearest_even(self) -> None:
        # Given: values below and on even and odd bfloat16 halfway boundaries
        device = require_gpu()
        source = _view_from_bits(
            [0x3F807FFF, 0x3F808000, 0x3F818000],
            unsigned_dtype=torch.uint32,
            value_dtype=torch.float32,
            device=device,
        )

        # When: explicit fp32-to-bf16 conversion reaches its declared store
        converted = dtype_conversion(source, ElementDataType.BF16)

        # Then: exact RNE ties preserve even low bits and increment odd low bits
        assert logical_bits(converted.result) == [0x3F80, 0x3F80, 0x3F82]

    @pytest.mark.parametrize(
        ("bits", "unsigned_dtype", "value_dtype", "destination_dtype"),
        [
            pytest.param(
                [0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x7F7FFFFF],
                torch.uint32,
                torch.float32,
                ElementDataType.FP32,
                id="fp32_equal",
            ),
            pytest.param(
                [0x0000, 0x8000, 0x0001, 0x8001, 0x7F7F],
                torch.uint16,
                torch.bfloat16,
                ElementDataType.BF16,
                id="bf16_equal",
            ),
        ],
    )
    def should_copy_equal_dtype_signed_zero_subnormal_and_maximum_finite_bits(
        self,
        bits: list[int],
        unsigned_dtype: torch.dtype,
        value_dtype: torch.dtype,
        destination_dtype: ElementDataType,
    ) -> None:
        # Given: exact finite edge bits in one equal-dtype retained route
        device = require_gpu()
        source = _view_from_bits(
            bits,
            unsigned_dtype=unsigned_dtype,
            value_dtype=value_dtype,
            device=device,
        )

        # When: conversion performs a fresh same-type load and store
        converted = dtype_conversion(source, destination_dtype)

        # Then: no identity shortcut, canonicalization, or bit loss occurs
        assert logical_bits(converted.result) == bits
        assert converted.result.descriptor.storage_identity != source.descriptor.storage_identity


@pytest.mark.parametrize(
    ("bits", "unsigned_dtype", "value_dtype", "destination_dtype"),
    [
        pytest.param(
            [0x3F800000, 0x40000000, 0x7FC00001],
            torch.uint32,
            torch.float32,
            ElementDataType.FP32,
            id="fp32_to_fp32_late_nan",
        ),
        pytest.param(
            [0x3F800000, 0x40000000, 0x7F800000],
            torch.uint32,
            torch.float32,
            ElementDataType.BF16,
            id="fp32_to_bf16_late_infinity",
        ),
        pytest.param(
            [0x3F800000, 0x40000000, 0x7F7FFFFF],
            torch.uint32,
            torch.float32,
            ElementDataType.BF16,
            id="fp32_to_bf16_late_finite_overflow",
        ),
        pytest.param(
            [0x3F80, 0x4000, 0x7FC1],
            torch.uint16,
            torch.bfloat16,
            ElementDataType.BF16,
            id="bf16_to_bf16_late_nan",
        ),
    ],
)
class WhenDTypeConversionFailsLateOnTriton:
    def should_publish_no_partial_result_and_leave_source_bits_unchanged(
        self,
        bits: list[int],
        unsigned_dtype: torch.dtype,
        value_dtype: torch.dtype,
        destination_dtype: ElementDataType,
    ) -> None:
        # Given: two finite values followed by an invalid load or destination store
        device = require_gpu()
        source = _view_from_bits(
            bits,
            unsigned_dtype=unsigned_dtype,
            value_dtype=value_dtype,
            device=device,
        )
        source_bits = logical_bits(source)
        exposed: DTypeConversionResult | None = None

        # When: the private status barrier observes the late strict failure
        def convert() -> None:
            nonlocal exposed
            exposed = dtype_conversion(source, destination_dtype)

        error = _capture_kernel_error(convert)

        # Then: no partial TensorView escapes and the borrowed source remains untouched
        assert error.code is KernelErrorCode.NONFINITE
        assert exposed is None
        assert logical_bits(source) == source_bits
