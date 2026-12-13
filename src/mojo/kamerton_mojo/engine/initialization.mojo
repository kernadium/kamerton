"""Atomic PRNG-001 materialization of one engine-owned parameter generation."""

from std.collections import List
from std.math import isfinite
from std.memory import bitcast

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    GraphParameterRole,
    ModelConfiguration,
    ParameterKind,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    plan_parameter_shapes,
)
from kamerton_mojo.data_type import ElementDataType, TensorView
from kamerton_mojo.engine.errors import ParameterInitializationError
from kamerton_mojo.engine.parameter_registry import (
    ParameterRegistry,
    ParameterRegistryEntry,
)
from kamerton_mojo.random_number_generation.errors import RandomInputError
from kamerton_mojo.random_number_generation.normal_conversion import (
    _indexed_normal,
)
from kamerton_mojo.random_number_generation.parameter_scale import (
    _inverse_square_root32,
    _multiply_positive_normal32,
)
from kamerton_mojo.random_number_generation.strict_scalar_math import (
    _StrictNormalMath,
)


comptime _FP32_STORAGE_BYTE_COUNT = UInt64(4)


def _map_parameter_scale_error(
    error: RandomInputError,
) -> ParameterInitializationError:
    if error == RandomInputError.parameter_scale_input_not_positive:
        return ParameterInitializationError.parameter_scale_input_not_positive
    if error == RandomInputError.parameter_scale_factor_not_positive_normal:
        return (
            ParameterInitializationError.parameter_scale_factor_not_positive_normal
        )
    if error == RandomInputError.parameter_scale_product_out_of_range:
        return ParameterInitializationError.parameter_scale_product_out_of_range
    return ParameterInitializationError.plan_mismatch


def _map_random_error(
    error: RandomInputError,
) -> ParameterInitializationError:
    if error == RandomInputError.random_matrix_ordinal_out_of_range:
        return ParameterInitializationError.random_matrix_ordinal_out_of_range
    if error == RandomInputError.sampler_attempt_out_of_range:
        return ParameterInitializationError.sampler_attempt_out_of_range
    if error == RandomInputError.normal_address_arithmetic_overflow:
        return ParameterInitializationError.normal_address_arithmetic_overflow
    if error == RandomInputError.normal_stream_out_of_range:
        return ParameterInitializationError.normal_stream_out_of_range
    if error == RandomInputError.normal_sampler_window_exhausted:
        return ParameterInitializationError.normal_sampler_window_exhausted
    if error == RandomInputError.strict_normal_math_input_invalid:
        return ParameterInitializationError.strict_normal_math_input_invalid
    if error == RandomInputError.strict_scalar_semantics_unsupported:
        return ParameterInitializationError.strict_scalar_semantics_unsupported
    return _map_parameter_scale_error(error)


def _matrix_ordinal(
    model: ModelConfiguration, descriptor: ParameterShapeDescriptor
) raises ParameterInitializationError -> UInt64:
    var role = descriptor.graph_role()
    if role == GraphParameterRole.input_projection_weight:
        return 0
    if role == GraphParameterRole.output_projection_weight:
        return UInt64(1) + UInt64(3) * UInt64(model.block_count())
    var block_ordinal: Int32
    try:
        block_ordinal = descriptor.block_ordinal()
    except _:
        raise ParameterInitializationError.plan_mismatch
    if role == GraphParameterRole.block_up_projection_weight:
        return UInt64(1) + UInt64(3) * UInt64(block_ordinal)
    if role == GraphParameterRole.block_gate_projection_weight:
        return UInt64(2) + UInt64(3) * UInt64(block_ordinal)
    if role == GraphParameterRole.block_down_projection_weight:
        return UInt64(3) + UInt64(3) * UInt64(block_ordinal)
    raise ParameterInitializationError.plan_mismatch


def _initialization_scale(
    model: ModelConfiguration, descriptor: ParameterShapeDescriptor
) raises ParameterInitializationError -> Float32:
    var role = descriptor.graph_role()
    var fan_in = model.intermediate_width()
    if role == GraphParameterRole.input_projection_weight:
        fan_in = model.input_width()
    elif (
        role == GraphParameterRole.block_up_projection_weight
        or role == GraphParameterRole.block_gate_projection_weight
        or role == GraphParameterRole.output_projection_weight
    ):
        fan_in = model.model_width()
    elif role != GraphParameterRole.block_down_projection_weight:
        raise ParameterInitializationError.plan_mismatch
    var base_scale: Float32
    try:
        base_scale = _inverse_square_root32(fan_in)
        if role != GraphParameterRole.block_down_projection_weight:
            return base_scale
        return _multiply_positive_normal32(
            base_scale, _inverse_square_root32(model.block_count())
        )
    except error:
        raise _map_random_error(error)


def _matrix_storage(
    model: ModelConfiguration,
    initialization_input: AuthenticatedInitializationInput,
    descriptor: ParameterShapeDescriptor,
    element_count: UInt64,
    normal_math: _StrictNormalMath,
) raises ParameterInitializationError -> List[UInt64]:
    var ordinal = _matrix_ordinal(model, descriptor)
    var scale = _initialization_scale(model, descriptor)
    var storage = List[UInt64](capacity=Int(element_count))
    for element_index in range(Int(element_count)):
        var normal: Float32
        try:
            normal = _indexed_normal(
                initialization_input.parameter_seed(),
                ordinal,
                UInt64(element_index),
                normal_math,
            )
        except error:
            raise _map_random_error(error)
        var value = normal_math.multiply32(normal, scale)
        if not isfinite(value):
            raise ParameterInitializationError.non_finite_value
        storage.append(UInt64(bitcast[DType.uint32](value)))
    return storage^


def _constant_storage(element_count: UInt64, bits: UInt32) -> List[UInt64]:
    return List[UInt64](length=Int(element_count), fill=UInt64(bits))


def _materialize_view(
    model: ModelConfiguration,
    initialization_input: AuthenticatedInitializationInput,
    descriptor: ParameterShapeDescriptor,
    normal_math: _StrictNormalMath,
) raises ParameterInitializationError -> TensorView:
    var shape: TensorShape
    try:
        shape = descriptor.shape()
    except _:
        raise ParameterInitializationError.plan_mismatch
    var element_count = shape.checked_element_count()
    if element_count > UInt64(Int.MAX) // _FP32_STORAGE_BYTE_COUNT:
        raise ParameterInitializationError.extent_unrepresentable
    var storage: List[UInt64]
    var kind = descriptor.kind()
    if kind == ParameterKind.matrix_weight:
        storage = _matrix_storage(
            model,
            initialization_input,
            descriptor,
            element_count,
            normal_math,
        )
    elif kind == ParameterKind.normalization_scale:
        storage = _constant_storage(element_count, UInt32(0x3F800000))
    elif kind == ParameterKind.bias:
        storage = _constant_storage(element_count, UInt32(0))
    else:
        raise ParameterInitializationError.plan_mismatch
    try:
        var fp32 = ElementDataType.from_identifier("fp32")
        return TensorView.contiguous(storage^, shape.dimensions(), fp32)
    except _:
        raise ParameterInitializationError.plan_mismatch


def _preflight(
    plan: ParameterShapePlan,
) raises ParameterInitializationError:
    if plan.descriptor_count() > Int64(Int.MAX):
        raise ParameterInitializationError.extent_unrepresentable
    for index in range(Int(plan.descriptor_count())):
        var descriptor: ParameterShapeDescriptor
        var shape: TensorShape
        try:
            descriptor = plan.descriptor_at(Int64(index))
            shape = descriptor.shape()
        except _:
            raise ParameterInitializationError.plan_mismatch
        if (
            shape.checked_element_count()
            > UInt64(Int.MAX) // _FP32_STORAGE_BYTE_COUNT
        ):
            raise ParameterInitializationError.extent_unrepresentable


struct InitializedEngine(Movable):
    """Sole owner of an immutable model and complete parameter generation."""

    var _model_configuration: ModelConfiguration
    var _initialization_input: Optional[AuthenticatedInitializationInput]
    var _parameter_registry: ParameterRegistry

    def __init__(
        out self,
        model_configuration: ModelConfiguration,
        initialization_input: Optional[AuthenticatedInitializationInput],
        var parameter_registry: ParameterRegistry,
    ):
        self._model_configuration = model_configuration
        self._initialization_input = initialization_input
        self._parameter_registry = parameter_registry^

    def model_configuration(self) -> ModelConfiguration:
        return self._model_configuration

    def has_initialization_input(self) -> Bool:
        return Bool(self._initialization_input)

    def parameter_seed(self) raises -> UInt64:
        if not self._initialization_input:
            raise Error("parameter_seed_unavailable_for_graph_capture")
        return self._initialization_input.value().parameter_seed()

    def parameter_count(self) -> UInt64:
        return self._parameter_registry.entry_count()

    def parameter_generation_id(self) -> String:
        return self._parameter_registry.parameter_generation_id()

    def parameter_fingerprint_sha256(self) -> String:
        return self._parameter_registry.parameter_fingerprint_sha256()

    def parameter_name_at(
        self, logical_index: UInt64
    ) raises ParameterInitializationError -> String:
        return self._parameter_registry.canonical_name_at(logical_index)

    def parameter_shape_at(
        self, logical_index: UInt64
    ) raises ParameterInitializationError -> List[UInt64]:
        return self._parameter_registry.shape_dimensions_at(logical_index)

    def parameter_storage_bits_at(
        self, logical_index: UInt64
    ) raises ParameterInitializationError -> List[UInt64]:
        return self._parameter_registry.storage_bits_at(logical_index)

    def parameter_logical_bits_at(
        self, parameter_index: UInt64, logical_index: UInt64
    ) raises ParameterInitializationError -> UInt64:
        return self._parameter_registry.logical_bits_at(
            parameter_index, logical_index
        )

    def find_parameter_storage_bits(
        self, canonical_name: String
    ) raises ParameterInitializationError -> List[UInt64]:
        return self._parameter_registry.find_storage_bits(canonical_name)

    def _retained_parameter_view_at(
        self, logical_index: UInt64
    ) raises ParameterInitializationError -> TensorView:
        return self._parameter_registry.retained_view_at(logical_index)

    def _adopt_parameter_registry(mut self, var candidate: ParameterRegistry):
        """Publish one authenticated candidate parameter registry."""
        self._parameter_registry._generation_validity.invalidate()
        self._parameter_registry = candidate^


def initialize(
    model_configuration: ModelConfiguration,
    initialization_input: AuthenticatedInitializationInput,
) raises ParameterInitializationError -> InitializedEngine:
    """Materialize privately, then publish one complete immutable engine owner."""
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model_configuration)
    except _:
        raise ParameterInitializationError.configuration
    _preflight(plan)
    var normal_math: _StrictNormalMath
    try:
        normal_math = _StrictNormalMath()
    except error:
        raise _map_random_error(error)
    var entries = List[ParameterRegistryEntry](
        capacity=Int(plan.descriptor_count())
    )
    for index in range(Int(plan.descriptor_count())):
        var descriptor: ParameterShapeDescriptor
        try:
            descriptor = plan.descriptor_at(Int64(index))
        except _:
            raise ParameterInitializationError.plan_mismatch
        var view = _materialize_view(
            model_configuration, initialization_input, descriptor, normal_math
        )
        entries.append(ParameterRegistryEntry(descriptor^, view^))
    var registry = ParameterRegistry(entries^)
    return InitializedEngine(
        model_configuration, initialization_input, registry^
    )
