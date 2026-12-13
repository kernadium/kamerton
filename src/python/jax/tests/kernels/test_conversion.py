"""Given/When/Then coverage for python_jax JAX dtype conversion."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
    TensorViewClass,
)
from kamerton_jax.kernels import (
    DIRECT_EXECUTION,
    KernelErrorCode,
    dtype_conversion,
)
from kernels.kernel_test_support import (
    capture_kernel_error,
    host_view,
    nonidentity_matrix_view,
    rocm_view,
)


class WhenDTypeConversionRouteIsInvalid:
    def should_refuse_destination_before_source_when_destination_is_not_admitted(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an authenticated source and every closed dtype outside the two destinations
        source = host_view(np.asarray([1], dtype=np.uint32))
        inspected: list[TensorView] = []
        monkeypatch.setattr(jax_backend, "reauthenticate_view", inspected.append)
        unsupported = (
            ElementDataType.FP64,
            ElementDataType.FP16,
            ElementDataType.UINT8,
            ElementDataType.INT8,
            ElementDataType.UINT32,
            ElementDataType.UINT64,
        )

        # When: each invalid destination is resolved ahead of the unsupported source
        errors = [
            capture_kernel_error(partial(dtype_conversion, source, destination_dtype))
            for destination_dtype in unsupported
        ]

        # Then: destination precedence is stable and the source remains uninspected
        assert all(error.code is KernelErrorCode.UNSUPPORTED_DESTINATION_DTYPE for error in errors)
        assert inspected == []

    def should_refuse_source_when_dtype_route_is_not_one_of_the_retained_three(self) -> None:
        # Given: fp16 and uint32 sources targeting otherwise supported destinations
        cases = (
            (host_view(np.asarray([1.0], dtype=np.float16)), ElementDataType.FP32),
            (host_view(np.asarray([1.0], dtype=np.float16)), ElementDataType.BF16),
            (host_view(np.asarray([1], dtype=np.uint32)), ElementDataType.BF16),
        )

        # When: each source reaches the closed route matrix
        errors = [
            capture_kernel_error(partial(dtype_conversion, source, destination_dtype))
            for source, destination_dtype in cases
        ]

        # Then: no silent source upcast or alternate precision route appears
        assert all(error.code is KernelErrorCode.UNSUPPORTED_SOURCE_DTYPE for error in errors)

    def should_refuse_a_nonidentity_view_when_direct_conversion_cannot_materialize(self) -> None:
        # Given: an fp32 source carrying a valid nonidentity transform descriptor
        source = nonidentity_matrix_view(host_view(np.ones((2, 2), dtype=np.float32)))

        # When: conversion reaches the direct-layout boundary without copy permission
        error = capture_kernel_error(lambda: dtype_conversion(source, ElementDataType.FP32))

        # Then: the view is honestly refused without hidden materialization
        assert error.code is KernelErrorCode.UNSUPPORTED_VIEW

    def should_refuse_cpu_when_no_rocm_conversion_route_is_present(self) -> None:
        # Given: an otherwise valid canonical fp32 source on the JAX CPU backend
        source = host_view(np.asarray([1.0], dtype=np.float32))

        # When: conversion reaches the physically authenticated device boundary
        error = capture_kernel_error(lambda: dtype_conversion(source, ElementDataType.FP32))

        # Then: a host conversion does not substitute for JAX ROCm execution
        assert error.code is KernelErrorCode.ROCM_DEVICE_REQUIRED


@pytest.mark.rocm
class WhenDTypeConversionExecutesOnRocm:
    def should_copy_equal_fp32_dtype_into_fresh_exact_storage(self) -> None:
        # Given: finite fp32 values containing signed zero and the least subnormal
        source_bits = np.asarray([0x80000000, 0x00000001, 0x3F800000], dtype=np.uint32)
        source = rocm_view(source_bits.view(np.float32))

        # When: equal-dtype conversion executes through a nonaliasing JAX device copy
        outcome = dtype_conversion(source, ElementDataType.FP32)
        result_bits = np.asarray(jax_backend.copy_to_host(outcome.result)).view(np.uint32)

        # Then: exact bytes and route observations are published in fresh storage
        assert result_bits.tolist() == source_bits.tolist()
        assert jax_backend.buffer_pointer(outcome.result) != jax_backend.buffer_pointer(source)
        descriptor = outcome.result.descriptor
        assert descriptor.rank == 1
        assert descriptor.shape_dimensions == (3,)
        assert descriptor.strides_elements == (1,)
        assert descriptor.storage_offset_elements == 0
        assert descriptor.storage_extent_elements == 3
        assert descriptor.axis_order == (0,)
        assert descriptor.transform == NormalizedLayoutTransform.identity(1)
        assert descriptor.element_dtype is ElementDataType.FP32
        assert outcome.source_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert outcome.source_dtype is ElementDataType.FP32
        assert outcome.destination_dtype is ElementDataType.FP32
        assert outcome.execution_disposition == DIRECT_EXECUTION
        assert outcome.materialization_record_count == 0

    def should_round_fp32_ties_to_even_when_destination_is_bfloat16(self) -> None:
        # Given: fp32 values below a tie and exactly on even and odd bf16 midpoints
        source_bits = np.asarray(
            [0x3F807FFF, 0x3F808000, 0x3F818000, 0x00000001, 0x80000000],
            dtype=np.uint32,
        )
        source = rocm_view(source_bits.view(np.float32))

        # When: JAX ROCm converts the complete source directly to bf16
        outcome = dtype_conversion(source, ElementDataType.BF16)
        result_bits = np.asarray(jax_backend.copy_to_host(outcome.result)).view(np.uint16)

        # Then: RNE, underflow, signed zero, descriptor, and fresh ownership are exact
        assert result_bits.tolist() == [0x3F80, 0x3F80, 0x3F82, 0, 0x8000]
        assert outcome.result.descriptor.shape_dimensions == (5,)
        assert outcome.result.descriptor.element_dtype is ElementDataType.BF16
        assert outcome.result.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert jax_backend.device_identity(outcome.result) == ("kDLROCM", 0)
        assert jax_backend.buffer_pointer(outcome.result) != jax_backend.buffer_pointer(source)

    def should_copy_equal_bfloat16_and_refuse_its_unadmitted_fp32_target(self) -> None:
        # Given: an admitted bf16 source created by the lawful fp32-to-bf16 route
        source = dtype_conversion(
            rocm_view(np.asarray([1.0, -2.0], dtype=np.float32)),
            ElementDataType.BF16,
        ).result
        source_bits = np.asarray(jax_backend.copy_to_host(source)).view(np.uint16)

        # When: equal-bf16 conversion runs and bf16-to-fp32 is requested separately
        outcome = dtype_conversion(source, ElementDataType.BF16)
        error = capture_kernel_error(lambda: dtype_conversion(source, ElementDataType.FP32))

        # Then: the third admitted route is exact and the unadmitted source route is typed
        result_bits = np.asarray(jax_backend.copy_to_host(outcome.result)).view(np.uint16)
        assert result_bits.tolist() == source_bits.tolist()
        assert jax_backend.buffer_pointer(outcome.result) != jax_backend.buffer_pointer(source)
        assert error.code is KernelErrorCode.UNSUPPORTED_SOURCE_DTYPE

    def should_preserve_shape_when_rank_is_zero_or_eight(self) -> None:
        # Given: one scalar source and one source at the admitted rank-eight boundary
        scalar = rocm_view(np.asarray(1.0, dtype=np.float32))
        rank_eight = rocm_view(
            np.asarray([2.0], dtype=np.float32).reshape((1, 1, 1, 1, 1, 1, 1, 1))
        )

        # When: rank-generic conversion executes at both descriptor boundaries
        scalar_result = dtype_conversion(scalar, ElementDataType.BF16).result
        rank_eight_result = dtype_conversion(rank_eight, ElementDataType.FP32).result

        # Then: both exact logical shapes survive in fresh canonical storage
        assert scalar_result.descriptor.shape_dimensions == ()
        assert rank_eight_result.descriptor.shape_dimensions == (1, 1, 1, 1, 1, 1, 1, 1)
        assert np.asarray(jax_backend.copy_to_host(scalar_result)).view(np.uint16).item() == 0x3F80
        assert np.asarray(jax_backend.copy_to_host(rank_eight_result)).reshape(-1).tolist() == [2.0]

    def should_fail_atomically_when_equal_fp32_source_is_nonfinite(self) -> None:
        # Given: an equal-dtype source whose final fp32 value is nonfinite
        source = rocm_view(np.asarray([1.0, np.nan], dtype=np.float32))

        # When: the post-copy device check validates the complete private result
        error = capture_kernel_error(lambda: dtype_conversion(source, ElementDataType.FP32))

        # Then: no result is published and the borrowed source remains unchanged
        assert error.code is KernelErrorCode.NONFINITE
        source_bits = np.asarray(jax_backend.copy_to_host(source)).view(np.uint32)
        assert source_bits[0] == 0x3F800000
        assert source_bits[1] & 0x7F800000 == 0x7F800000

    def should_fail_atomically_when_bfloat16_destination_overflows(self) -> None:
        # Given: finite fp32 maximum storage whose bf16 conversion becomes infinity
        source = rocm_view(np.asarray([np.finfo(np.float32).max], dtype=np.float32))

        # When: a separate post-conversion device check observes the private infinity
        error = capture_kernel_error(lambda: dtype_conversion(source, ElementDataType.BF16))

        # Then: no result is published and a subsequent finite conversion succeeds
        assert error.code is KernelErrorCode.NONFINITE
        retry = dtype_conversion(
            rocm_view(np.asarray([3.0], dtype=np.float32)),
            ElementDataType.BF16,
        )
        assert np.asarray(jax_backend.copy_to_host(retry.result)).view(np.uint16).tolist() == [
            0x4040
        ]
