"""Optimizer-owned fresh-output fp32 AdamW32 device program."""

from kamerton_mojo.optimizer.adamw32_math import (
    _AdamW32Element,
    _AdamW32Hyperparameters,
    _AdamW32Values,
    _adamw32_values,
)
from std.atomic import Atomic, Ordering
from std.builtin.device_passable import DevicePassable, DeviceTypeEncoder
from std.memory import MutOpaquePointer
from max.gpu import block_dim, block_idx, thread_idx
from kamerton_mojo.optimizer.device_program.pointers import (
    DeviceFloat32Pointer,
    DeviceInt32Pointer,
    DeviceUInt8Pointer,
    DeviceUInt64Pointer,
)
from kamerton_mojo.data_type.ordered_fp32 import (
    _multiply32,
)


@fieldwise_init
struct _AdamW32DeviceScalars(DevicePassable, ImplicitlyCopyable):
    """Resolved raw launch scalars, with no configuration or state custody."""

    comptime device_type = Self

    var cohort_base: Int32
    var cohort_stride: Int32
    var cohort_mapping: Int32
    var beta_one: Float32
    var beta_two: Float32
    var learning_rate: Float32
    var optimizer_epsilon: Float32
    var weight_decay: Float32
    var decay_enabled: Int32

    @staticmethod
    def get_type_name() -> String:
        return "_AdamW32DeviceScalars"

    def _to_device_type(
        self,
        mut encoder: Some[DeviceTypeEncoder],
        target: MutOpaquePointer[_],
    ):
        # This scalar-only record uses the SDK's target-aware identity encoding.
        encoder.encode(self, target)

    @always_inline
    def hyperparameters(self) -> _AdamW32Hyperparameters:
        # Forward selected values to the existing arithmetic owner unchanged.
        return _AdamW32Hyperparameters(
            self.beta_one,
            self.beta_two,
            self.learning_rate,
            self.optimizer_epsilon,
            self.weight_decay,
            self.decay_enabled != 0,
        )


@always_inline
def _adamw32_parameter_location(
    element_count: Int32,
    status: DeviceInt32Pointer,
    scalars: _AdamW32DeviceScalars,
) -> Tuple[Int, Int]:
    """Reject bounds/status before any moment read, then resolve the cohort."""

    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index >= Int(element_count):
        return (-1, -1)
    if Atomic[Int32].load[ordering=Ordering.RELAXED](status) != 0:
        return (-1, -1)
    var cohort_offset = logical_index
    if scalars.cohort_mapping == 1:
        cohort_offset = logical_index // Int(scalars.cohort_stride)
    elif scalars.cohort_mapping == 2:
        cohort_offset = logical_index % Int(scalars.cohort_stride)
    return (logical_index, Int(scalars.cohort_base) + cohort_offset)


@always_inline
def _adamw32_scalar_transition(
    element: _AdamW32Element,
    hyperparameters: _AdamW32Hyperparameters,
) -> _AdamW32Values:
    """Retain intermediate validity alongside the ordered scalar candidates."""

    return _adamw32_values(element, hyperparameters)


@always_inline
def _record_adamw32_non_finite(status: DeviceInt32Pointer, failure_code: Int32):
    # A finite output can hide an infinite bias-corrected second moment.
    # Parallel failures retain the first status without racing its publication.
    # Ordered stream completion and the existing metadata copy supply visibility;
    # this status atomic does not publish or adopt candidate tensor contents.
    var expected = Int32(0)
    _ = Atomic[Int32].compare_exchange[
        DType.int32,
        success_ordering=Ordering.RELAXED,
        failure_ordering=Ordering.RELAXED,
    ](status, expected, failure_code)


def fill_fp32_device_kernel(
    destination: DeviceFloat32Pointer,
    value: Float32,
    element_count: Int32,
):
    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index < Int(element_count):
        destination.unsafe_offset(logical_index)[] = value


def fill_uint64_device_kernel(
    destination: DeviceUInt64Pointer,
    value: UInt64,
    element_count: Int32,
):
    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index < Int(element_count):
        destination.unsafe_offset(logical_index)[] = value


def advance_adamw32_products_device_kernel(
    first_products: DeviceFloat32Pointer,
    second_products: DeviceFloat32Pointer,
    next_first_products: DeviceFloat32Pointer,
    next_second_products: DeviceFloat32Pointer,
    active_cohorts: DeviceUInt8Pointer,
    beta_one: Float32,
    beta_two: Float32,
    cohort_count: Int32,
):
    """Advance every active cohort exactly once in ordered binary32."""

    var cohort_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if cohort_index >= Int(cohort_count):
        return
    if active_cohorts.unsafe_offset(cohort_index)[] == 0:
        next_first_products.unsafe_offset(
            cohort_index
        )[] = first_products.unsafe_offset(cohort_index)[]
        next_second_products.unsafe_offset(
            cohort_index
        )[] = second_products.unsafe_offset(cohort_index)[]
        return
    next_first_products.unsafe_offset(cohort_index)[] = _multiply32(
        first_products.unsafe_offset(cohort_index)[], beta_one
    )
    next_second_products.unsafe_offset(cohort_index)[] = _multiply32(
        second_products.unsafe_offset(cohort_index)[], beta_two
    )


def advance_adamw32_update_count_device_kernel(
    update_count: DeviceUInt64Pointer,
    next_update_count: DeviceUInt64Pointer,
    status: DeviceInt32Pointer,
    overflow_status: Int32,
):
    if block_idx.x != 0 or thread_idx.x != 0:
        return
    var current = update_count[]
    if current == UInt64.MAX:
        if status[] == 0:
            status[] = overflow_status
        next_update_count[] = current
        return
    next_update_count[] = current + UInt64(1)


def adamw32_parameter_device_kernel(
    parameter: DeviceFloat32Pointer,
    gradient: DeviceFloat32Pointer,
    first_moment: DeviceFloat32Pointer,
    second_moment: DeviceFloat32Pointer,
    next_first_products: DeviceFloat32Pointer,
    next_second_products: DeviceFloat32Pointer,
    next_parameter: DeviceFloat32Pointer,
    next_first_moment: DeviceFloat32Pointer,
    next_second_moment: DeviceFloat32Pointer,
    active_cohorts: DeviceUInt8Pointer,
    element_count: Int32,
    scalars: _AdamW32DeviceScalars,
    status: DeviceInt32Pointer,
    nonfinite_failure_code: Int32,
):
    """Apply the frozen decay-first AdamW32 scalar order to one tensor."""

    var location = _adamw32_parameter_location(element_count, status, scalars)
    var logical_index = location[0]
    if logical_index < 0:
        return
    var cohort_index = location[1]
    if active_cohorts.unsafe_offset(cohort_index)[] == 0:
        next_parameter.unsafe_offset(logical_index)[] = parameter.unsafe_offset(
            logical_index
        )[]
        next_first_moment.unsafe_offset(
            logical_index
        )[] = first_moment.unsafe_offset(logical_index)[]
        next_second_moment.unsafe_offset(
            logical_index
        )[] = second_moment.unsafe_offset(logical_index)[]
        return
    var next_first_product = next_first_products.unsafe_offset(cohort_index)[]
    var next_second_product = next_second_products.unsafe_offset(cohort_index)[]
    var candidate = _adamw32_scalar_transition(
        _AdamW32Element(
            parameter.unsafe_offset(logical_index)[],
            gradient.unsafe_offset(logical_index)[],
            first_moment.unsafe_offset(logical_index)[],
            second_moment.unsafe_offset(logical_index)[],
            next_first_product,
            next_second_product,
        ),
        scalars.hyperparameters(),
    )
    if not candidate.all_intermediates_finite:
        _record_adamw32_non_finite(status, nonfinite_failure_code)
        return
    next_parameter.unsafe_offset(logical_index)[] = candidate.parameter
    next_first_moment.unsafe_offset(logical_index)[] = candidate.first
    next_second_moment.unsafe_offset(logical_index)[] = candidate.second
