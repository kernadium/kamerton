"""Given/When/Then coverage for python_jax JAX SiLU forward."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import (
    ElementDataType,
    TensorViewClass,
)
from kamerton_jax.kernels import (
    DIRECT_EXECUTION,
    KernelErrorCode,
    dtype_conversion,
    silu_forward,
)
from kernels.kernel_test_support import (
    assert_bits_unchanged,
    assert_canonical_fp32_rocm_output,
    assert_distinct_buffers,
    capture_kernel_error,
    host_view,
    nonidentity_matrix_view,
    rocm_view,
    snapshot_bits,
)


class WhenSiluForwardInputContractIsInvalid:
    def should_refuse_non_tensor_when_the_public_boundary_is_invoked(self) -> None:
        # Given: a raw array that never passed TensorView admission
        source = np.asarray([1.0], dtype=np.float32)

        # When: the array reaches the public SiLU boundary directly
        error = capture_kernel_error(lambda: silu_forward(source))  # type: ignore[arg-type] # negative control: non-TensorView input

        # Then: no backend object is accepted as an implicit public tensor
        assert error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE

    def should_refuse_non_fp32_when_the_direct_subset_has_no_native_route(self) -> None:
        # Given: canonical fp16 and uint32 views on the selected CPU test device
        sources = (
            host_view(np.asarray([1.0], dtype=np.float16)),
            host_view(np.asarray([1], dtype=np.uint32)),
        )

        # When: each non-fp32 representation reaches direct-route selection
        errors = [capture_kernel_error(partial(silu_forward, source)) for source in sources]

        # Then: neither storage dtype is silently widened
        assert all(error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE for error in errors)

    def should_refuse_a_nonidentity_view_when_materialization_is_not_permitted(self) -> None:
        # Given: a valid fp32 allocation with a nonidentity logical transform
        source = nonidentity_matrix_view(host_view(np.ones((2, 2), dtype=np.float32)))

        # When: SiLU reaches a direct route with no materialization permission
        error = capture_kernel_error(lambda: silu_forward(source))

        # Then: the unsupported view is typed without a hidden copy
        assert error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE

    def should_refuse_cpu_when_no_rocm_silu_route_is_present(self) -> None:
        # Given: an otherwise valid canonical fp32 source on the JAX CPU backend
        source = host_view(np.asarray([1.0], dtype=np.float32))

        # When: execution reaches the physically authenticated device boundary
        error = capture_kernel_error(lambda: silu_forward(source))

        # Then: host arithmetic does not substitute for the declared ROCm route
        assert error.code is KernelErrorCode.ROCM_DEVICE_REQUIRED


@pytest.mark.rocm
class WhenSiluForwardExecutesOnRocm:
    def should_evaluate_both_stable_branches_into_fresh_storage(self) -> None:
        # Given: signed zero, subnormal-store, saturation, and stable-exp cases
        source_values = np.asarray(
            [
                -0.0,
                0.0,
                np.finfo(np.float32).tiny,
                -np.finfo(np.float32).tiny,
                np.finfo(np.float32).max,
                -np.finfo(np.float32).max,
                -100.0,
                100.0,
            ],
            dtype=np.float32,
        ).reshape(2, 4)
        source = rocm_view(source_values)
        source_before = np.asarray(jax_backend.copy_to_host(source)).view(np.uint32).copy()

        # When: two direct JAX evaluations run while both outputs remain live
        first = silu_forward(source)
        second = silu_forward(source)
        first_host = np.asarray(jax_backend.copy_to_host(first.silu_gate))
        second_host = np.asarray(jax_backend.copy_to_host(second.silu_gate))

        # Then: stable branches, exact stores, repeatability, and ownership are proven
        expected_prefix = [
            0x80000000,
            0x00000000,
            0x00400000,
            0x80400000,
            0x7F7FFFFF,
            0x80000000,
        ]
        assert first_host.view(np.uint32).reshape(-1)[:6].tolist() == expected_prefix
        assert first_host.view(np.uint32).tolist() == second_host.view(np.uint32).tolist()
        source_after = np.asarray(jax_backend.copy_to_host(source)).view(np.uint32)
        assert source_after.tolist() == source_before.tolist()
        assert np.isfinite(first_host).all()
        negative_large_bits = int(first_host.reshape(-1)[6].view(np.uint32))
        assert negative_large_bits & 0x80000000 == 0x80000000
        assert negative_large_bits & 0x7F800000 == 0
        assert negative_large_bits & 0x007FFFFF != 0
        assert first_host.reshape(-1)[7] == np.float32(100.0)
        assert_distinct_buffers((source, first.silu_gate, second.silu_gate))
        assert first.execution_disposition == DIRECT_EXECUTION
        assert first.materialization_record_count == 0
        assert first.gate_projection_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert_canonical_fp32_rocm_output(first.silu_gate, (2, 4), (4, 1), 8)

    def should_preserve_shape_when_rank_is_zero_or_eight(self) -> None:
        # Given: canonical fp32 inputs at both admitted rank boundaries
        scalar = rocm_view(np.asarray(-0.0, dtype=np.float32))
        rank_eight = rocm_view(
            np.asarray([-1.0, 1.0], dtype=np.float32).reshape((1, 1, 1, 1, 1, 1, 1, 2))
        )

        # When: rank-generic SiLU executes at both descriptor boundaries
        scalar_result = silu_forward(scalar).silu_gate
        rank_eight_result = silu_forward(rank_eight).silu_gate

        # Then: exact logical shapes and scalar signed zero survive publication
        assert scalar_result.descriptor.shape_dimensions == ()
        assert rank_eight_result.descriptor.shape_dimensions == (1, 1, 1, 1, 1, 1, 1, 2)
        scalar_bits = np.asarray(jax_backend.copy_to_host(scalar_result)).view(np.uint32)
        assert scalar_bits.item() == 0x80000000

    def should_match_midrange_fp32_known_answers_when_both_branches_execute(self) -> None:
        # Given: ordinary negative and positive values on both stable sigmoid branches
        source = rocm_view(np.asarray([-2.0, -1.0, 1.0, 2.0], dtype=np.float32))

        # When: SiLU evaluates the nonlinear midrange through JAX ROCm
        outcome = silu_forward(source)

        # Then: the pinned runtime route stores the retained fp32 code points
        observed = np.asarray(jax_backend.copy_to_host(outcome.silu_gate)).view(np.uint32)
        assert observed.tolist() == [0xBE7420A9, 0xBE89B2B1, 0x3F3B26A8, 0x3FE17BEA]

    def should_refuse_bfloat16_when_no_native_silu_route_is_claimed(self) -> None:
        # Given: authenticated bf16 storage produced by the prior direct conversion atom
        source = dtype_conversion(
            rocm_view(np.asarray([1.0], dtype=np.float32)),
            ElementDataType.BF16,
        ).result

        # When: the source reaches the current fp32-only SiLU execution subset
        error = capture_kernel_error(lambda: silu_forward(source))

        # Then: bf16 is refused explicitly rather than silently widened to fp32
        assert error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE

    def should_fail_atomically_when_input_is_nonfinite(self) -> None:
        # Given: every nonfinite identity and a separate finite retry source
        sources = [
            rocm_view(np.asarray([value], dtype=np.float32)) for value in (np.inf, -np.inf, np.nan)
        ]
        source_bits = snapshot_bits(sources)

        # When: the device finite predicate observes each private evaluation
        errors = [capture_kernel_error(partial(silu_forward, source)) for source in sources]

        # Then: nothing is published, borrowed inputs survive, and the operation remains reusable
        assert all(error.code is KernelErrorCode.NONFINITE for error in errors)
        assert_bits_unchanged(sources, source_bits)
        retry = silu_forward(rocm_view(np.asarray([2.0], dtype=np.float32)))
        assert np.asarray(jax_backend.copy_to_host(retry.silu_gate)).item() > 1.0
