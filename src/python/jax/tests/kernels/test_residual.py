"""Given/When/Then coverage for the public python_jax JAX residual operator."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from inspect import signature

import numpy as np
import pytest

from kamerton_jax import kernels
from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import (
    NormalizedLayoutTransform,
    TensorViewClass,
)
from kamerton_jax.kernels import (
    DIRECT_EXECUTION,
    KernelErrorCode,
    residual_forward,
)
from kamerton_jax.kernels._direct_route import DirectExecutionResult
from kernels.kernel_test_support import (
    assert_canonical_fp32_rocm_output,
    capture_kernel_error,
    host_view,
    nonidentity_matrix_view,
    rocm_view,
)


class WhenDirectResultMetadataIsInspected:
    @pytest.mark.parametrize(
        "result_type",
        (
            pytest.param(kernels.DTypeConversionResult, id="conversion"),
            pytest.param(kernels.DenseForwardResult, id="dense-forward"),
            pytest.param(kernels.MatrixMultiplicationResult, id="matrix"),
            pytest.param(kernels.MeanSquaredErrorForwardResult, id="mse-forward"),
            pytest.param(kernels.ResidualForwardResult, id="residual-forward"),
            pytest.param(kernels.RmsNormForwardResult, id="rms-forward"),
            pytest.param(kernels.SiluForwardResult, id="silu-forward"),
            pytest.param(kernels.SoftmaxCrossEntropyForwardResult, id="softmax-forward"),
            pytest.param(kernels.SwiGluForwardResult, id="swiglu-forward"),
        ),
    )
    def should_keep_fieldless_observations_and_frozen_records(
        self, result_type: type[DirectExecutionResult]
    ) -> None:
        # Given: The real result classes, without allocating or executing any JAX tensor.
        result = object.__new__(result_type)
        fields = tuple(signature(result_type).parameters)
        # When: Metadata is inherited from its one fieldless owner, not copied per operator.
        disposition = result.execution_disposition
        materializations = result.materialization_record_count
        # Then: Public observations, constructor fields, frozen slots and no-dict storage remain.
        assert disposition == DIRECT_EXECUTION and materializations == 0
        assert DirectExecutionResult.__slots__ == ()
        assert fields
        assert fields == vars(result_type)["__slots__"]
        assert not hasattr(result, "__dict__")
        assert "execution_disposition" not in vars(result_type)
        assert "materialization_record_count" not in vars(result_type)
        with pytest.raises(FrozenInstanceError):
            setattr(result, fields[0], object())


class WhenResidualInputContractIsInvalid:
    def should_refuse_rank_mismatch_when_an_operand_is_not_a_matrix(self) -> None:
        # Given: one rank-one and one rank-two authenticated fp32 CPU view
        residual_stream = host_view(np.asarray([1.0, 2.0], dtype=np.float32))
        down_projection = host_view(np.asarray([[1.0, 2.0]], dtype=np.float32))

        # When: the residual operator validates ranks before selecting a device route
        error = capture_kernel_error(lambda: residual_forward(residual_stream, down_projection))

        # Then: rank mismatch is explicit and no fallback output is published
        assert error.code is KernelErrorCode.RANK_MISMATCH

    def should_refuse_dimension_mismatch_when_matrix_shapes_differ(self) -> None:
        # Given: two rank-two authenticated fp32 CPU views with distinct dimensions
        residual_stream = host_view(np.ones((1, 2), dtype=np.float32))
        down_projection = host_view(np.ones((2, 1), dtype=np.float32))

        # When: the residual operator validates its GRAPH-001 shape equality
        error = capture_kernel_error(lambda: residual_forward(residual_stream, down_projection))

        # Then: dimension mismatch is returned before any device execution
        assert error.code is KernelErrorCode.DIMENSION_MISMATCH

    def should_refuse_fp16_when_the_direct_subset_requires_fp32(self) -> None:
        # Given: equal-shaped canonical fp16 JAX views
        residual_stream = host_view(np.ones((1, 2), dtype=np.float16))
        down_projection = host_view(np.ones((1, 2), dtype=np.float16))

        # When: the residual operator binds its first direct dtype route
        error = capture_kernel_error(lambda: residual_forward(residual_stream, down_projection))

        # Then: unsupported dtype is typed rather than silently widened
        assert error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE

    def should_refuse_a_nonidentity_view_when_materialization_is_not_permitted(self) -> None:
        # Given: a JAX allocation carrying a valid nonidentity transform descriptor
        transposed = nonidentity_matrix_view(host_view(np.ones((2, 2), dtype=np.float32)))
        direct_view = jax_backend.admit_array(
            jax_backend.logical_array(host_view(np.ones((2, 2), dtype=np.float32))),
            NormalizedLayoutTransform.identity(2),
        )

        # When: a non-direct layout reaches an operation with no materialization request
        error = capture_kernel_error(lambda: residual_forward(transposed, direct_view))

        # Then: the view is honestly refused and no hidden copy occurs
        assert error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE

    def should_refuse_cpu_when_no_rocm_execution_route_is_present(self) -> None:
        # Given: otherwise valid canonical fp32 views on the JAX CPU backend
        residual_stream = host_view(np.ones((1, 2), dtype=np.float32))
        down_projection = host_view(np.ones((1, 2), dtype=np.float32))

        # When: execution reaches the physically authenticated device boundary
        error = capture_kernel_error(lambda: residual_forward(residual_stream, down_projection))

        # Then: CPU arithmetic is not substituted for the declared ROCm route
        assert error.code is KernelErrorCode.ROCM_DEVICE_REQUIRED


@pytest.mark.rocm
class WhenResidualForwardExecutesOnRocm:
    def should_publish_exact_subnormal_and_signed_zero_results_in_fresh_storage(self) -> None:
        # Given: canonical fp32 ROCm arrays containing ordinary, signed-zero, and subnormal values
        least_subnormal = np.asarray([1], dtype=np.uint32).view(np.float32)[0]
        residual_stream = rocm_view(
            np.asarray(
                [
                    [-0.0, least_subnormal, -least_subnormal],
                    [1.0, -2.0, 3.0],
                    [
                        np.asarray([0x00800001], dtype=np.uint32).view(np.float32)[0],
                        np.asarray([0x80800001], dtype=np.uint32).view(np.float32)[0],
                        0.5,
                    ],
                ],
                dtype=np.float32,
            )
        )
        down_projection = rocm_view(
            np.asarray(
                [
                    [-0.0, 0.0, -0.0],
                    [3.0, 2.0, -1.0],
                    [
                        np.asarray([0x80800000], dtype=np.uint32).view(np.float32)[0],
                        np.asarray([0x00800000], dtype=np.uint32).view(np.float32)[0],
                        0.25,
                    ],
                ],
                dtype=np.float32,
            )
        )

        # When: residual addition executes through the JIT-compiled JAX ROCm path
        result = residual_forward(residual_stream, down_projection)
        result_bits = (
            np.asarray(jax_backend.copy_to_host(result.next_residual_stream))
            .view(np.uint32)
            .reshape(-1)
        )

        # Then: bytes, route observations, device, and fresh ownership all match the contract
        assert result_bits.tolist() == [
            0x80000000,
            0x00000001,
            0x80000001,
            0x40800000,
            0,
            0x40000000,
            0x00000001,
            0x80000001,
            0x3F400000,
        ]
        assert result.execution_disposition == DIRECT_EXECUTION
        assert result.materialization_record_count == 0
        assert result.residual_stream_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert result.down_projection_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert_canonical_fp32_rocm_output(result.next_residual_stream, (3, 3), (3, 1), 9)
        assert jax_backend.buffer_pointer(result.next_residual_stream) not in {
            jax_backend.buffer_pointer(residual_stream),
            jax_backend.buffer_pointer(down_projection),
        }

    def should_fail_atomically_when_finite_fp32_operands_overflow(self) -> None:
        # Given: finite maximum-fp32 ROCm inputs whose sum is not finite
        maximum = np.finfo(np.float32).max
        residual_stream = rocm_view(np.asarray([[maximum]], dtype=np.float32))
        down_projection = rocm_view(np.asarray([[maximum]], dtype=np.float32))

        # When: fp32 residual evaluation overflows inside the private candidate result
        error = capture_kernel_error(lambda: residual_forward(residual_stream, down_projection))

        # Then: nonfinite failure is typed before any output becomes observable
        assert error.code is KernelErrorCode.NONFINITE
        retry = residual_forward(
            rocm_view(np.asarray([[1.0]], dtype=np.float32)),
            rocm_view(np.asarray([[2.0]], dtype=np.float32)),
        )
        assert np.asarray(jax_backend.copy_to_host(retry.next_residual_stream)).tolist() == [[3.0]]
