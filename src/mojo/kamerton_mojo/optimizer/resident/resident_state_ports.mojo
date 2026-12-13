"""Optimizer-owned resident state descriptors and raw initialization requests.

Logical configuration, continuity and moment inventory never enter the runtime
adapter. Buffer indices are opaque references into an adapter-owned arena.
"""

from std.collections import List
from std.memory import bitcast
from kamerton_mojo.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceContinuity,
    _continuity_for_update,
)
from kamerton_mojo.optimizer.device.device_update_authority import (
    _OptimizerDeviceUpdateAuthority,
)
from kamerton_mojo.optimizer.device.device_update_plan import (
    _device_update_plan,
)
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.gradient_identity import (
    gradient_identity_transport_layout,
    GradientIdentityTransportLayout,
)
from kamerton_mojo.optimizer.state_support.state_factory import (
    _cohort_count,
    _descriptor,
    _shape,
    _scale_count,
    _uses_blockwise_q8,
)


@fieldwise_init
struct _ResidentBufferInitialization(Copyable, Movable):
    """One raw typed buffer allocation/fill, not an optimizer state container."""

    var storage_identifier: String
    var element_count: UInt64
    var fill_bits: UInt64


@fieldwise_init
struct _ResidentParameterLayout(Copyable, Movable):
    var canonical_name: String
    var element_count: UInt64
    var first_values: Int
    var first_scales: Int
    var second_values: Int
    var second_scales: Int

    def uses_blockwise_q8(self) -> Bool:
        return self.first_scales >= 0


struct _ResidentInitializationRequest(Movable):
    var buffers: List[_ResidentBufferInitialization]
    var parameters: List[_ResidentParameterLayout]
    var first_products: Int
    var second_products: Int
    var update_count: Int
    var gradient_template: List[UInt8]
    var gradient_payload_offsets: List[Int]
    var gradient_crc_offsets: List[Int]

    def __init__(
        out self,
        var layout: GradientIdentityTransportLayout,
        var buffers: List[_ResidentBufferInitialization],
        var parameters: List[_ResidentParameterLayout],
        first_products: Int,
        second_products: Int,
        update_count: Int,
    ):
        self.buffers = buffers^
        self.parameters = parameters^
        self.first_products = first_products
        self.second_products = second_products
        self.update_count = update_count
        var fields = layout^.take_fields()
        self.gradient_template = fields.template.take()
        self.gradient_payload_offsets = fields.payload_offsets.take()
        self.gradient_crc_offsets = fields.crc_offsets.take()


struct _OptimizerResidentState(Movable):
    """Backend-free policy/continuity owner; runner binds its opaque buffer slots."""

    var configuration: OptimizerConfiguration
    var generation: String
    var parameters: List[_ResidentParameterLayout]
    var first_products: Int
    var second_products: Int
    var update_count: Int
    var continuity: Optional[_OptimizerDeviceContinuity]

    def __init__(
        out self,
        configuration: OptimizerConfiguration,
        generation: String,
        var parameters: List[_ResidentParameterLayout],
        first_products: Int,
        second_products: Int,
        update_count: Int,
    ):
        self.configuration = configuration
        self.generation = generation
        self.parameters = parameters^
        self.first_products = first_products
        self.second_products = second_products
        self.update_count = update_count
        self.continuity = Optional[_OptimizerDeviceContinuity]()

    def require_generation(self, generation: String) raises OptimizerStateError:
        if self.generation != generation:
            raise OptimizerStateError.configuration_mismatch


@fieldwise_init
struct _ResidentInitializationCandidate(Movable):
    var state: _OptimizerResidentState
    var request: _ResidentInitializationRequest

    def take_state(deinit self) -> _OptimizerResidentState:
        return self.state^


def _append_resident_buffer(
    mut requests: List[_ResidentBufferInitialization],
    storage_identifier: String,
    count: UInt64,
    fill_bits: UInt64,
) raises OptimizerStateError -> Int:
    if count == 0 or count > UInt64(Int.MAX):
        raise OptimizerStateError.extent_unrepresentable
    var slot = len(requests)
    requests.append(
        _ResidentBufferInitialization(storage_identifier, count, fill_bits)
    )
    return slot


def _resident_initialization(
    model: ModelConfiguration,
    configuration: OptimizerConfiguration,
    generation: String,
) raises OptimizerStateError -> _ResidentInitializationCandidate:
    """Derive the complete moment inventory once, before any adapter allocation."""
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except _:
        raise OptimizerStateError.extent_unrepresentable
    var buffers = List[_ResidentBufferInitialization]()
    var parameters = List[_ResidentParameterLayout]()
    for parameter_index in range(Int(plan.descriptor_count())):
        var descriptor = _descriptor(plan, Int64(parameter_index))
        var count: UInt64
        try:
            count = _shape(descriptor).checked_element_count()
        except _:
            raise OptimizerStateError.extent_unrepresentable
        var first_scales = -1
        var second_scales = -1
        var first_values: Int
        var second_values: Int
        if _uses_blockwise_q8(configuration.optimizer_variant(), descriptor):
            # OPT-STATE: signed zero encodes127; unsigned zero encodes0.
            first_values = _append_resident_buffer(buffers, "uint8", count, 127)
            first_scales = _append_resident_buffer(
                buffers, "fp32", _scale_count(count), 0
            )
            second_values = _append_resident_buffer(buffers, "uint8", count, 0)
            second_scales = _append_resident_buffer(
                buffers, "fp32", _scale_count(count), 0
            )
        else:
            first_values = _append_resident_buffer(buffers, "fp32", count, 0)
            second_values = _append_resident_buffer(buffers, "fp32", count, 0)
        parameters.append(
            _ResidentParameterLayout(
                descriptor.canonical_name(),
                count,
                first_values,
                first_scales,
                second_values,
                second_scales,
            )
        )
    var cohort_count = _cohort_count(model)
    var one = UInt64(bitcast[DType.uint32](Float32(1)))
    var first_products = _append_resident_buffer(
        buffers, "fp32", cohort_count, one
    )
    var second_products = _append_resident_buffer(
        buffers, "fp32", cohort_count, one
    )
    var update_count = _append_resident_buffer(buffers, "uint64", 1, 0)
    var state = _OptimizerResidentState(
        configuration,
        generation,
        parameters^,
        first_products,
        second_products,
        update_count,
    )
    var gradient_layout: GradientIdentityTransportLayout
    try:
        gradient_layout = gradient_identity_transport_layout(model)
    except _:
        raise OptimizerStateError.extent_unrepresentable
    var request = _ResidentInitializationRequest(
        gradient_layout^,
        buffers^,
        state.parameters.copy(),
        first_products,
        second_products,
        update_count,
    )
    return _ResidentInitializationCandidate(state^, request^)


@fieldwise_init
struct _ResidentUpdateScalars(ImplicitlyCopyable):
    """Already-selected numerical program arguments, never configuration/policy."""

    var beta_one: Float32
    var beta_two: Float32
    var learning_rate: Float32
    var epsilon: Float32
    var weight_decay: Float32
    var cohort_base: Int
    var cohort_stride: Int
    var cohort_mapping: Int
    var decay_enabled: Bool


@fieldwise_init
struct _ResidentParameterUpdate(Movable):
    """Optimizer-to-runner selection; adapters receive only its raw operands."""

    var canonical_name: String
    var element_count: Int
    var first_values: Int
    var first_scales: Int
    var second_values: Int
    var second_scales: Int
    var scalars: _ResidentUpdateScalars
    var touched_blocks: List[UInt8]

    def uses_blockwise_q8(self) -> Bool:
        return self.first_scales >= 0


@fieldwise_init
struct _ResidentNumericalUpdateRequest(Movable):
    var active_cohorts: List[UInt8]
    var parameters: List[_ResidentParameterUpdate]
    var beta_one: Float32
    var beta_two: Float32


@fieldwise_init
struct _ResidentUpdateRequest(Movable):
    var numerical: _ResidentNumericalUpdateRequest
    var continuity: _OptimizerDeviceContinuity

    def take_continuity(deinit self) -> _OptimizerDeviceContinuity:
        return self.continuity^


def _resident_update_continuity(
    current: _OptimizerResidentState,
    authority: _OptimizerDeviceUpdateAuthority,
    observed_count: UInt64,
) raises OptimizerStateError -> _OptimizerDeviceContinuity:
    authority.require_source_count(observed_count)
    return _continuity_for_update(current.continuity, authority, observed_count)


def _resident_update_request(
    model: ModelConfiguration,
    current: _OptimizerResidentState,
    authority: _OptimizerDeviceUpdateAuthority,
    var continuity: _OptimizerDeviceContinuity,
) raises OptimizerStateError -> _ResidentUpdateRequest:
    """Authenticate metadata and choose cohort/q8/decay policy in the optimizer."""
    var policy = _device_update_plan(
        model, current.configuration, authority.freeze_selection
    )
    if len(policy.parameters) != len(current.parameters):
        raise OptimizerStateError.parameter_plan_mismatch
    var parameters = List[_ResidentParameterUpdate](
        capacity=len(current.parameters)
    )
    var configuration = current.configuration
    for index in range(len(current.parameters)):
        ref descriptor = current.parameters[index]
        ref selection = policy.parameters[index]
        if (
            descriptor.canonical_name != selection.canonical_name
            or descriptor.element_count != UInt64(selection.element_count)
            or descriptor.uses_blockwise_q8() != selection.uses_q8
        ):
            raise OptimizerStateError.parameter_plan_mismatch
        var scalars = _ResidentUpdateScalars(
            configuration.beta_one(),
            configuration.beta_two(),
            configuration.learning_rate(),
            configuration.optimizer_epsilon(),
            configuration.weight_decay(),
            selection.cohort_base,
            selection.cohort_stride,
            selection.cohort_mapping,
            selection.decay_enabled,
        )
        parameters.append(
            _ResidentParameterUpdate(
                descriptor.canonical_name,
                selection.element_count,
                descriptor.first_values,
                descriptor.first_scales,
                descriptor.second_values,
                descriptor.second_scales,
                scalars,
                selection.touched_blocks.copy(),
            )
        )
    return _ResidentUpdateRequest(
        _ResidentNumericalUpdateRequest(
            policy.active_cohorts.copy(),
            parameters^,
            configuration.beta_one(),
            configuration.beta_two(),
        ),
        continuity^,
    )


def _resident_accept_update(
    mut state: _OptimizerResidentState,
    var continuity: _OptimizerDeviceContinuity,
    authority: _OptimizerDeviceUpdateAuthority,
) raises OptimizerStateError -> String:
    """Derive the same transaction identity before the runner's atomic exchange."""
    var generation = authority.derive_generation()
    continuity.generation = generation
    state.generation = generation
    state.continuity = Optional[_OptimizerDeviceContinuity](continuity^)
    return generation
