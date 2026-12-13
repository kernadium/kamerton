"""Private graph-free MAX apply and finite-intermediate device regressions.

Derived overflow witness: binary32 beta2/product 0.95, second moment FP32_MAX,
and age one make the corrected second moment about 19 * FP32_MAX. Its square
root is infinite, yet direction zero and all three stored candidates are finite.
Two adjacent elements exercise concurrent failure publication, not timing.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import isfinite
from std.memory import bitcast
from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine._internal.max_gpu_adamw32_adapter import (
    _build_adamw_parameter_launch_buffers,
    enqueue_max_gpu_adamw32_parameter,
)
from kamerton_mojo.engine._internal.max_gpu_optimizer_helpers import (
    gpu_update_scalars,
)
from kamerton_mojo.engine._internal.max_gpu_q8_optimizer_adapter import (
    enqueue_max_gpu_hybrid_q8_adamw_parameter,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelParameterOptimizerBuffers,
)
from kamerton_mojo.engine.device_backend import STATUS_NON_FINITE
from kamerton_mojo.engine.max_gpu.max_gpu_activation_launch import (
    enqueue_max_gpu_finite_scan,
)
from kamerton_mojo.engine.max_gpu.max_gpu_backend_ops import (
    gpu_upload_f32,
    gpu_upload_u8,
)
from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    open_max_gpu_device_context,
)
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import GpuBufferSlot
from kamerton_mojo.optimizer.adamw32_math import (
    _AdamW32Element,
    _AdamW32Hyperparameters,
    _adamw32_values,
)
from kamerton_mojo.optimizer.q8.q8_codebooks import _q8_codebook_upload_request
from kamerton_mojo.optimizer.resident.resident_state_ports import (
    _ResidentParameterUpdate,
    _ResidentUpdateScalars,
)
from tests.max_gpu.native.max_gpu_native_optimizer_support import _exercise
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_fp32_bits,
    _device_int32,
    _zero_int32_buffer,
)


comptime _GuardState = ModelParameterOptimizerBuffers[
    GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
]


def _guard_moment_state[
    uses_q8: Bool
](
    context: DeviceContext, first: Float32, second: Float32
) raises -> _GuardState:
    if uses_q8:
        # The actual codec's positive endpoint is exactly one, so persisted
        # scales decode to the same supplied finite moments as the fp32 route.
        return _GuardState(
            "guard",
            GpuBufferSlot(
                gpu_upload_u8(context, List[UInt8](length=2, fill=UInt8(255)))
            ),
            GpuBufferSlot(
                gpu_upload_f32(context, List[Float32](length=1, fill=first))
            ),
            GpuBufferSlot(
                gpu_upload_u8(context, List[UInt8](length=2, fill=UInt8(255)))
            ),
            GpuBufferSlot(
                gpu_upload_f32(context, List[Float32](length=1, fill=second))
            ),
        )
    return _GuardState(
        "guard",
        GpuBufferSlot(
            gpu_upload_f32(context, List[Float32](length=2, fill=first))
        ),
        GpuBufferSlot(
            gpu_upload_f32(context, List[Float32](length=2, fill=second))
        ),
    )


def _require_hidden_intermediate_overflow(second: Float32) raises:
    var candidate = _adamw32_values(
        _AdamW32Element(
            parameter=1,
            gradient=1,
            first_moment=Float32(1e30),
            second_moment=second,
            next_first_product=Float32(0.9),
            next_second_product=Float32(0.95),
        ),
        _AdamW32Hyperparameters(
            beta_one=Float32(0.9),
            beta_two=Float32(0.95),
            learning_rate=Float32(0.01),
            epsilon=Float32(1e-8),
            weight_decay=0,
            decay_enabled=False,
        ),
    )
    assert_equal(candidate.all_intermediates_finite, False)
    assert_equal(candidate.parameter, Float32(1))
    assert_equal(isfinite(candidate.first), True)
    assert_equal(isfinite(candidate.second), True)


def _guard_update_policy[
    uses_q8: Bool
](active: Bool) -> _ResidentParameterUpdate:
    var scalars = _ResidentUpdateScalars(
        beta_one=Float32(0.9),
        beta_two=Float32(0.95),
        learning_rate=Float32(0.01),
        epsilon=Float32(1e-8),
        weight_decay=0,
        cohort_base=0,
        cohort_stride=1,
        cohort_mapping=0,
        decay_enabled=False,
    )
    return _ResidentParameterUpdate(
        canonical_name="guard",
        element_count=2,
        first_values=0,
        first_scales=1 if uses_q8 else -1,
        second_values=2,
        second_scales=3 if uses_q8 else -1,
        scalars=scalars,
        touched_blocks=List[UInt8](length=1, fill=UInt8(active)),
    )


def _assert_intermediate_guard_result[
    uses_q8: Bool
](
    context: DeviceContext,
    mut status: DeviceBuffer[DType.int32],
    mut parameter: DeviceBuffer[DType.float32],
    mut next_parameter: DeviceBuffer[DType.float32],
    mut next_first: DeviceBuffer[DType.float32],
    mut next_second: DeviceBuffer[DType.float32],
    active: Bool,
    first: Float32,
    second: Float32,
    expected_status: Int32,
) raises -> Int32:
    var actual_status = _device_int32(context, status)
    print(
        "intermediate-guard",
        "q8" if uses_q8 else "fp32",
        "active",
        active,
        "status",
        actual_status,
    )
    if actual_status == 0:
        var bits = _device_fp32_bits(context, next_parameter)
        print("intermediate-guard parameter bits", bits[0], bits[1])
    assert_equal(
        _device_fp32_bits(context, parameter),
        List[UInt32](length=2, fill=bitcast[DType.uint32](Float32(1))),
    )
    if actual_status != 0 or expected_status == STATUS_NON_FINITE:
        return actual_status
    var parameter_bits = _device_fp32_bits(context, next_parameter)
    var first_bits = _device_fp32_bits(context, next_first)
    var second_bits = _device_fp32_bits(context, next_second)
    for index in range(2):
        if active:
            assert_equal(
                isfinite(bitcast[DType.float32](parameter_bits[index])), True
            )
            assert_equal(
                parameter_bits[index] == bitcast[DType.uint32](Float32(1)),
                False,
            )
        else:
            assert_equal(
                parameter_bits[index], bitcast[DType.uint32](Float32(1))
            )
            assert_equal(first_bits[index], bitcast[DType.uint32](first))
            assert_equal(second_bits[index], bitcast[DType.uint32](second))
    return actual_status


def _enqueue_guard_update[
    uses_q8: Bool
](
    context: DeviceContext,
    mut state: _GuardState,
    mut parameter: DeviceBuffer[DType.float32],
    mut gradient: DeviceBuffer[DType.float32],
    mut first_products: DeviceBuffer[DType.float32],
    mut second_products: DeviceBuffer[DType.float32],
    mut next_parameter: DeviceBuffer[DType.float32],
    mut next_first: DeviceBuffer[DType.float32],
    mut next_second: DeviceBuffer[DType.float32],
    mut active_cohorts: DeviceBuffer[DType.uint8],
    policy: _ResidentParameterUpdate,
    mut status: DeviceBuffer[DType.int32],
) raises:
    var codebooks = _q8_codebook_upload_request()
    var signed = gpu_upload_u8(context, codebooks.signed)
    var unsigned = gpu_upload_u8(context, codebooks.unsigned)
    var launch = _build_adamw_parameter_launch_buffers(
        parameter,
        gradient,
        first_products,
        second_products,
        next_parameter,
        next_first,
        next_second,
        active_cohorts,
        gpu_update_scalars(policy.scalars),
        status,
        STATUS_NON_FINITE,
        64,
    )
    if uses_q8:
        enqueue_max_gpu_hybrid_q8_adamw_parameter(
            context,
            launch,
            state.q8_first_codes[0].buf,
            state.q8_first_scales[0].buf,
            state.q8_second_codes[0].buf,
            state.q8_second_scales[0].buf,
            signed,
            unsigned,
        )
    else:
        enqueue_max_gpu_adamw32_parameter(
            context,
            launch,
            state.fp32_first[0].buf,
            state.fp32_second[0].buf,
        )
    enqueue_max_gpu_finite_scan[DType.float32](
        context, next_parameter, 2, status, STATUS_NON_FINITE
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        context, next_first, 2, status, STATUS_NON_FINITE
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        context, next_second, 2, status, STATUS_NON_FINITE
    )


def _exercise_intermediate_guard[
    uses_q8: Bool
](active: Bool, second: Float32, expected_status: Int32) raises -> Int32:
    var context = open_max_gpu_device_context()
    var first = Float32(1e30)
    var state = _guard_moment_state[uses_q8](context, first, second)
    var parameter = gpu_upload_f32(
        context, List[Float32](length=2, fill=Float32(1))
    )
    var gradient = gpu_upload_f32(
        context, List[Float32](length=2, fill=Float32(1))
    )
    var first_products = gpu_upload_f32(
        context, List[Float32](length=2, fill=Float32(0.9))
    )
    var second_products = gpu_upload_f32(
        context, List[Float32](length=2, fill=Float32(0.95))
    )
    var active_cohorts = gpu_upload_u8(
        context, List[UInt8](length=2, fill=UInt8(active))
    )
    var next_parameter = context.enqueue_create_buffer[DType.float32](2)
    var next_first = context.enqueue_create_buffer[DType.float32](2)
    var next_second = context.enqueue_create_buffer[DType.float32](2)
    var status = _zero_int32_buffer(context)
    var policy = _guard_update_policy[uses_q8](active)
    _enqueue_guard_update[uses_q8](
        context,
        state,
        parameter,
        gradient,
        first_products,
        second_products,
        next_parameter,
        next_first,
        next_second,
        active_cohorts,
        policy,
        status,
    )
    return _assert_intermediate_guard_result[uses_q8](
        context=context,
        status=status,
        parameter=parameter,
        next_parameter=next_parameter,
        next_first=next_first,
        next_second=next_second,
        active=active,
        first=first,
        second=second,
        expected_status=expected_status,
    )


def test_should_apply_independent_gradients_when_max_optimizer_is_adamw32() raises:
    # Given: The helper authenticates independent fp32 and bf16 gradient artifacts.
    # When: Actual MAX AdamW32 applies each authenticated ordinary gradient set.
    _exercise("adamw32", "fp32")
    _exercise("adamw32", "bf16")
    # Then: The helper verifies exact output artifacts and the single update count.


def test_should_apply_independent_gradients_when_max_optimizer_is_hybrid_q8() raises:
    # Given: The helper authenticates independent fp32 and bf16 gradient artifacts.
    # When: Actual MAX hybrid q8 applies each authenticated ordinary gradient set.
    _exercise("hybrid_blockwise_adamw8bit", "fp32")
    _exercise("hybrid_blockwise_adamw8bit", "bf16")
    # Then: The helper verifies exact output artifacts and the single update count.


def test_should_refuse_ordinary_apply_when_authenticated_gradient_bytes_change() raises:
    # Given: The helper changes ordinary gradient bytes after authentication.
    # When: Actual MAX preparation rechecks the retained gradient artifact.
    _exercise("adamw32", "fp32", changed=True)
    # Then: The helper verifies refusal before executing a device update.


def test_should_refuse_both_device_routes_when_corrected_second_moment_overflows() raises:
    # Given: Finite stored age-one moments whose correction overflows binary32.
    var second = bitcast[DType.float32](UInt32(0x7F7FFFFF))
    _require_hidden_intermediate_overflow(second)
    # When: Both actual device programs update the active cohorts.
    var fp32_status = _exercise_intermediate_guard[False](
        active=True, second=second, expected_status=STATUS_NON_FINITE
    )
    var q8_status = _exercise_intermediate_guard[True](
        active=True, second=second, expected_status=STATUS_NON_FINITE
    )
    # Then: Each helper requires the existing non-finite status, not a zero update.
    assert_equal(fp32_status, STATUS_NON_FINITE)
    assert_equal(q8_status, STATUS_NON_FINITE)


def test_should_preserve_both_device_routes_when_overflow_witness_cohorts_are_frozen() raises:
    # Given: The same finite stored moments, with every cohort frozen.
    var second = bitcast[DType.float32](UInt32(0x7F7FFFFF))
    # When: Both actual device programs copy rather than correct those moments.
    var fp32_status = _exercise_intermediate_guard[False](
        active=False, second=second, expected_status=Int32(0)
    )
    var q8_status = _exercise_intermediate_guard[True](
        active=False, second=second, expected_status=Int32(0)
    )
    # Then: Each helper requires success and bit-identical parameter/moment storage.
    assert_equal(fp32_status, Int32(0))
    assert_equal(q8_status, Int32(0))


def test_should_update_both_device_routes_when_bias_correction_remains_finite() raises:
    # Given: The adjacent age-one witness with a finite corrected second moment.
    # When: Both actual device programs update active cohorts.
    var fp32_status = _exercise_intermediate_guard[False](
        active=True, second=Float32(1), expected_status=Int32(0)
    )
    var q8_status = _exercise_intermediate_guard[True](
        active=True, second=Float32(1), expected_status=Int32(0)
    )
    # Then: Each helper requires a finite, nonzero update and successful scans.
    assert_equal(fp32_status, Int32(0))
    assert_equal(q8_status, Int32(0))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
