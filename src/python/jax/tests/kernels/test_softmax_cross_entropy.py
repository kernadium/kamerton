"""Given/When/Then coverage for python_jax JAX softmax cross entropy forward."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kamerton_python_test_support.softmax_reference import (
    binary32_ulp_distance,
    binary64_softmax_cross_entropy_reference,
)

from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorViewClass,
)
from kamerton_jax.kernels import (
    DIRECT_EXECUTION,
    KernelError,
    KernelErrorCode,
    dtype_conversion,
    softmax_cross_entropy_forward,
)
from kamerton_jax.kernels.softmax_cross_entropy import _stable_softmax_cross_entropy
from kernels.kernel_test_support import (
    assert_bits_unchanged,
    assert_distinct_buffers,
    capture_kernel_error,
    host_view,
    nonidentity_matrix_view,
    nonidentity_vector_view,
    refusal_keeping_inputs,
    refusals_with_each_role_replaced,
    rocm_view,
    snapshot_bits,
)


class WhenSoftmaxCrossEntropyForwardInputContractIsInvalid:
    def should_refuse_rank_mismatch_when_each_operand_has_the_wrong_rank(self) -> None:
        # Given: valid-shaped peers plus wrong-rank substitutes for both roles
        vector_logits = host_view(np.ones(2, dtype=np.float32))
        matrix_logits = host_view(np.ones((1, 2), dtype=np.float32))
        vector_index = host_view(np.asarray([0], dtype=np.uint32))
        matrix_index = host_view(np.asarray([[0]], dtype=np.uint32))

        # When: each role reaches its frozen rank boundary
        errors = refusals_with_each_role_replaced(
            softmax_cross_entropy_forward,
            (matrix_logits, vector_index),
            (vector_logits, matrix_index),
        )

        # Then: both structural failures precede device execution
        assert all(error.code is KernelErrorCode.RANK_MISMATCH for error in errors)

    def should_refuse_dimension_mismatch_when_batch_extents_differ(self) -> None:
        # Given: two rows of logits but only one class index
        logits = host_view(np.ones((2, 3), dtype=np.float32))
        class_index = host_view(np.asarray([0], dtype=np.uint32))

        # When: operands reach the batch-dimension relation
        error = capture_kernel_error(lambda: softmax_cross_entropy_forward(logits, class_index))

        # Then: the mismatch is typed before class-index reads
        assert error.code is KernelErrorCode.DIMENSION_MISMATCH

    def should_refuse_wrong_dtypes_when_each_role_has_no_direct_route(self) -> None:
        # Given: fp16 logits and int8 targets alongside valid peers
        fp32_logits = host_view(np.ones((1, 2), dtype=np.float32))
        fp16_logits = host_view(np.ones((1, 2), dtype=np.float16))
        uint32_index = host_view(np.asarray([0], dtype=np.uint32))
        int8_index = host_view(np.asarray([0], dtype=np.int8))

        # When: each unadmitted dtype occupies its public role
        errors = refusals_with_each_role_replaced(
            softmax_cross_entropy_forward, (fp32_logits, uint32_index), (fp16_logits, int8_index)
        )

        # Then: neither value is silently converted into the direct route
        assert all(error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE for error in errors)

    def should_refuse_nonidentity_views_when_each_role_cannot_materialize(self) -> None:
        # Given: nonidentity logits and class-index transforms plus direct peers
        transformed_logits = nonidentity_matrix_view(host_view(np.ones((2, 2), dtype=np.float32)))
        transformed_index = nonidentity_vector_view(host_view(np.asarray([0, 1], dtype=np.uint32)))
        direct_logits = host_view(np.ones((2, 2), dtype=np.float32))
        direct_index = host_view(np.asarray([0, 1], dtype=np.uint32))

        # When: each transformed input reaches direct-route selection
        errors = refusals_with_each_role_replaced(
            softmax_cross_entropy_forward,
            (direct_logits, direct_index),
            (transformed_logits, transformed_index),
        )

        # Then: no implicit materialization changes either view
        assert all(error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE for error in errors)

    def should_refuse_cpu_when_no_rocm_softmax_route_is_present(self) -> None:
        # Given: otherwise valid canonical inputs on the JAX CPU backend
        logits = host_view(np.ones((1, 2), dtype=np.float32))
        class_index = host_view(np.asarray([0], dtype=np.uint32))

        # When: execution reaches the physical device boundary
        error = capture_kernel_error(lambda: softmax_cross_entropy_forward(logits, class_index))

        # Then: CPU math does not substitute for the ROCm route
        assert error.code is KernelErrorCode.ROCM_DEVICE_REQUIRED


class WhenSoftmaxCrossEntropyFormulaEvaluatesMultipleColumns:
    def should_avoid_near_zero_log_cancellation_and_preserve_ties_across_four_columns(
        self,
    ) -> None:
        # Given: confident rows (including a 16-logit margin where naive +1/B - 1/B pullback
        # cancellation exceeds 1000 binary32 ULPs) and a tied-maximum four-column row
        confident_logits = np.asarray([[10.0, 2.0, 1.0, 0.0]], dtype=np.float32)
        confident_class = np.asarray([0], dtype=np.uint32)
        very_confident_logits = np.asarray([[16.0, 0.0, -1.0, -2.0]], dtype=np.float32)
        very_confident_class = np.asarray([0], dtype=np.uint32)
        mixed_logits = np.asarray(
            [[10.0, 2.0, 1.0, 0.0], [1000.0, 1000.0, 995.0, 990.0]],
            dtype=np.float32,
        )
        mixed_classes = np.asarray([0, 1], dtype=np.uint32)
        expected_confident_loss, _, _ = binary64_softmax_cross_entropy_reference(
            confident_logits, confident_class
        )
        expected_very_confident_loss, _, expected_very_confident_gradient = (
            binary64_softmax_cross_entropy_reference(very_confident_logits, very_confident_class)
        )
        expected_mixed_loss, expected_probabilities, expected_gradient = (
            binary64_softmax_cross_entropy_reference(mixed_logits, mixed_classes)
        )

        # When: the binary32 log1p formula and its jax.grad pullback evaluate on four columns
        confident_loss, _, confident_finite = _stable_softmax_cross_entropy(
            jnp.asarray(confident_logits), jnp.asarray(confident_class)
        )
        very_confident_loss, _, very_confident_finite = _stable_softmax_cross_entropy(
            jnp.asarray(very_confident_logits), jnp.asarray(very_confident_class)
        )
        very_confident_gradient = jax.grad(
            lambda logits: _stable_softmax_cross_entropy(logits, jnp.asarray(very_confident_class))[
                0
            ]
        )(jnp.asarray(very_confident_logits))
        mixed_loss, mixed_probability, mixed_finite = _stable_softmax_cross_entropy(
            jnp.asarray(mixed_logits), jnp.asarray(mixed_classes)
        )
        logits_gradient = jax.grad(
            lambda logits: _stable_softmax_cross_entropy(logits, jnp.asarray(mixed_classes))[0]
        )(jnp.asarray(mixed_logits))

        # Then: losses, probabilities, and jax.grad stay within derived binary32 ULP bounds of
        # independent binary64 references and tied maxima stay bit-identical.
        # Bound derivation (all integer logits make shifted_logits exact, and B in {1, 2} makes
        # / B exact):
        # - Loss (<= 1 ULP): exp(<= 0.5-1 ULP) summed over 3 non-max terms and mapped through
        #   log1p(s) (condition number s / ((1 + s) log(1 + s)) <= 1) stays within 1 ULP.
        # - Probabilities (<= 2 ULP): exp(shifted) (<= 1 ULP) / (1 + non_maximum_sum) (<= 1 ULP).
        # - jax.grad (<= 2 ULP): zeroing row_shift when y == k computes -s / (B * (1 + s))
        #   directly instead of subtracting 1/B from (1 - s/(1 + s))/B (which cancels on large
        #   logit margins), matching the <= 2 ULP exp/div bound.
        assert bool(confident_finite) and bool(very_confident_finite) and bool(mixed_finite)
        assert float(confident_loss) > 0.0 and float(very_confident_loss) > 0.0
        assert binary32_ulp_distance(np.float32(confident_loss), expected_confident_loss) <= 1
        assert (
            binary32_ulp_distance(np.float32(very_confident_loss), expected_very_confident_loss)
            <= 1
        )
        assert binary32_ulp_distance(np.float32(mixed_loss), expected_mixed_loss) <= 1
        probability_array = np.asarray(mixed_probability, dtype=np.float32)
        probability_bits = probability_array.view(np.uint32)
        assert int(probability_bits[1, 0]) == int(probability_bits[1, 1])
        assert all(
            binary32_ulp_distance(actual, expected) <= 2
            for actual, expected in zip(
                probability_array.flat, expected_probabilities.flat, strict=True
            )
        )
        gradient_array = np.asarray(logits_gradient, dtype=np.float32)
        assert all(
            binary32_ulp_distance(actual, expected) <= 2
            for actual, expected in zip(gradient_array.flat, expected_gradient.flat, strict=True)
        )
        very_confident_gradient_array = np.asarray(very_confident_gradient, dtype=np.float32)
        assert all(
            binary32_ulp_distance(actual, expected) <= 2
            for actual, expected in zip(
                very_confident_gradient_array.flat,
                expected_very_confident_gradient.flat,
                strict=True,
            )
        )


@pytest.mark.rocm
class WhenSoftmaxCrossEntropyForwardExecutesOnRocm:
    def should_publish_stable_batch_mean_and_probabilities_in_fresh_storage(self) -> None:
        # Given: extreme equal-logit rows whose unstabilized exponentials overflow or underflow
        logits = rocm_view(np.asarray([[1000.0, 1000.0], [-1000.0, -1000.0]], np.float32))
        class_index = rocm_view(np.asarray([0, 1], dtype=np.uint32))
        sources = (logits, class_index)
        source_bits = snapshot_bits(sources)

        # When: two stable evaluations run while every allocation remains live
        first = softmax_cross_entropy_forward(logits, class_index)
        second = softmax_cross_entropy_forward(logits, class_index)
        first_loss = np.asarray(jax_backend.copy_to_host(first.loss)).view(np.uint32)
        second_loss = np.asarray(jax_backend.copy_to_host(second.loss)).view(np.uint32)
        probability = np.asarray(jax_backend.copy_to_host(first.softmax_probability))

        # Then: batch mean, local repeatability, descriptors, and ownership are explicit
        assert probability.view(np.uint32).tolist() == [[0x3F000000, 0x3F000000]] * 2
        assert first_loss.item() == 0x3F317218
        assert second_loss.item() == first_loss.item()
        assert_bits_unchanged(sources, source_bits)
        assert_distinct_buffers(
            (
                *sources,
                first.loss,
                first.softmax_probability,
                second.loss,
                second.softmax_probability,
            )
        )
        assert first.execution_disposition == DIRECT_EXECUTION
        assert first.materialization_record_count == 0
        assert first.logits_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert first.class_index_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert first.loss.descriptor.rank == 0
        assert first.loss.descriptor.element_dtype is ElementDataType.FP32
        descriptor = first.softmax_probability.descriptor
        assert descriptor.rank == 2
        assert descriptor.shape_dimensions == (2, 2)
        assert descriptor.strides_elements == (2, 1)
        assert descriptor.storage_offset_elements == 0
        assert descriptor.storage_extent_elements == 4
        assert descriptor.axis_order == (0, 1)
        assert descriptor.transform == NormalizedLayoutTransform.identity(2)
        assert descriptor.element_dtype is ElementDataType.FP32
        assert jax_backend.device_identity(first.loss) == ("kDLROCM", 0)
        assert jax_backend.device_identity(first.softmax_probability) == ("kDLROCM", 0)

    def should_refuse_out_of_range_classes_before_indexed_execution(self) -> None:
        # Given: valid logits and both just-outside and maximum uint32 class indices
        logits = rocm_view(np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
        invalid_indices = (
            rocm_view(np.asarray([0, 2], dtype=np.uint32)),
            rocm_view(np.asarray([0, np.iinfo(np.uint32).max], dtype=np.uint32)),
        )

        # When: the dedicated device preflight examines each index vector
        errors = [
            capture_kernel_error(partial(softmax_cross_entropy_forward, logits, class_index))
            for class_index in invalid_indices
        ]

        # Then: indexed loss evaluation never substitutes clamping and a valid retry succeeds
        assert all(error.code is KernelErrorCode.CLASS_INDEX_OUT_OF_RANGE for error in errors)
        retry = softmax_cross_entropy_forward(
            logits,
            rocm_view(np.asarray([0, 1], dtype=np.uint32)),
        )
        assert np.isfinite(np.asarray(jax_backend.copy_to_host(retry.loss))).all()

    def should_refuse_bfloat16_when_no_native_logits_route_is_claimed(self) -> None:
        # Given: authenticated bf16 logits and a valid uint32 class index
        fp32 = rocm_view(np.ones((1, 2), dtype=np.float32))
        bf16 = dtype_conversion(fp32, ElementDataType.BF16).result
        class_index = rocm_view(np.asarray([0], dtype=np.uint32))

        # When: bf16 logits reach the current direct execution subset
        error = capture_kernel_error(lambda: softmax_cross_entropy_forward(bf16, class_index))

        # Then: the operand is refused instead of silently widened
        assert error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE

    def should_fail_atomically_when_logits_or_private_loss_are_nonfinite(self) -> None:
        # Given: nonfinite logits and finite extremes whose stabilized row loss overflows
        maximum = np.finfo(np.float32).max
        cases = (
            np.asarray([[np.inf, 0.0]], np.float32),
            np.asarray([[np.nan, 0.0]], np.float32),
            np.asarray([[maximum, -maximum]], np.float32),
        )
        class_index = rocm_view(np.asarray([1], dtype=np.uint32))

        # When: each private result reaches the finite publication predicate
        errors: list[KernelError] = []
        for values in cases:
            logits = rocm_view(values)
            errors.append(
                refusal_keeping_inputs(
                    partial(softmax_cross_entropy_forward, logits, class_index), (logits,)
                )
            )

        # Then: no output is returned, inputs survive, and a finite retry remains available
        assert all(error.code is KernelErrorCode.NONFINITE for error in errors)
        retry = softmax_cross_entropy_forward(
            rocm_view(np.asarray([[0.0, 0.0]], dtype=np.float32)),
            class_index,
        )
        assert np.isfinite(np.asarray(jax_backend.copy_to_host(retry.loss))).all()
