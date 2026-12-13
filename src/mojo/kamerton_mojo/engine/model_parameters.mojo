"""Device-generic GRAPH-001 parameter buffers shared by CPU and MAX GPU."""

from std.collections import List
from std.math import isfinite
from std.memory import Pointer, bitcast

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ModelConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_mojo.configuration.parameter_shapes import _block_name
from kamerton_mojo.data_type import ElementDataType
from kamerton_mojo.engine.device_backend import (
    ComputeBackend,
    DeviceBufferSlot,
    ModelExecutionFailure,
)
from kamerton_mojo.engine.initialization import InitializedEngine
from kamerton_mojo.engine.portable.portable_payload_encoding import (
    encode_portable_checkpoint_payload,
)
from kamerton_mojo.engine.portable.portable_tensor_payload import (
    PortableTensorPayload,
)
from kamerton_mojo.engine.state import capture_parameters


def _checked_extent(
    first: Int, second: Int
) raises ModelExecutionFailure -> Int:
    if first <= 0 or second <= 0:
        raise ModelExecutionFailure.usage("model_parameters:invalid_dimension")
    var left = UInt64(first)
    var right = UInt64(second)
    if left > UInt64(Int32.MAX) // right:
        raise ModelExecutionFailure.execution(
            "model_parameters:extent_overflow"
        )
    return Int(left * right)


def _block_parameter_name(
    block_number: Int32, suffix: String
) raises ModelExecutionFailure -> String:
    try:
        return _block_name(block_number, suffix)
    except _:
        raise ModelExecutionFailure.execution(
            "model_parameters:parameter_name_unavailable"
        )


def _source_fp32_values(
    source: InitializedEngine, canonical_name: String, expected_count: Int
) raises ModelExecutionFailure -> List[Float32]:
    var bits: List[UInt64]
    try:
        bits = source.find_parameter_storage_bits(canonical_name)
    except _:
        raise ModelExecutionFailure.execution(
            "model_parameters:parameter_source_unavailable"
        )
    if len(bits) != expected_count:
        raise ModelExecutionFailure.execution(
            "model_parameters:parameter_shape_mismatch"
        )
    var values = List[Float32](capacity=expected_count)
    for word in bits:
        if word > UInt64(UInt32.MAX):
            raise ModelExecutionFailure.execution(
                "model_parameters:parameter_dtype_mismatch"
            )
        var value = bitcast[DType.float32](UInt32(word))
        if not isfinite(value):
            raise ModelExecutionFailure.non_finite()
        values.append(value)
    return values^


struct ModelBlockParameters[Buf: DeviceBufferSlot](Movable):
    """Parameter slots for one GRAPH-001 residual block on any backend."""

    var normalization_scale: Self.Buf
    var up_projection_weight: Self.Buf
    var gate_projection_weight: Self.Buf
    var down_projection_weight: Self.Buf

    def __init__(
        out self,
        var normalization_scale: Self.Buf,
        var up_projection_weight: Self.Buf,
        var gate_projection_weight: Self.Buf,
        var down_projection_weight: Self.Buf,
    ):
        self.normalization_scale = normalization_scale^
        self.up_projection_weight = up_projection_weight^
        self.gate_projection_weight = gate_projection_weight^
        self.down_projection_weight = down_projection_weight^


struct ModelParameters[Buf: DeviceBufferSlot](Movable):
    """Complete GRAPH-001 parameter buffers on either CPU RAM or MAX GPU VRAM."""

    var input_projection_weight: Self.Buf
    var blocks: List[ModelBlockParameters[Self.Buf]]
    var final_normalization_scale: Self.Buf
    var output_projection_weight: Self.Buf
    var output_bias: List[Self.Buf]

    def __init__(
        out self,
        var input_projection_weight: Self.Buf,
        var blocks: List[ModelBlockParameters[Self.Buf]],
        var final_normalization_scale: Self.Buf,
        var output_projection_weight: Self.Buf,
        var output_bias: List[Self.Buf],
    ):
        self.input_projection_weight = input_projection_weight^
        self.blocks = blocks^
        self.final_normalization_scale = final_normalization_scale^
        self.output_projection_weight = output_projection_weight^
        self.output_bias = output_bias^

    def buffer_count(self) -> UInt64:
        return UInt64(3 + 4 * len(self.blocks) + len(self.output_bias))

    def slot_count(self) -> Int:
        return 3 + 4 * len(self.blocks) + len(self.output_bias)

    def slot_ptr(
        mut self, index: Int
    ) raises -> Pointer[Self.Buf, MutAnyOrigin]:
        if index == 0:
            return Pointer(to=self.input_projection_weight).unsafe_origin_cast[
                MutAnyOrigin
            ]()
        var block_end = 1 + 4 * len(self.blocks)
        if index < block_end:
            var rel = index - 1
            var block_idx = rel // 4
            var field = rel % 4
            if field == 0:
                return Pointer(
                    to=self.blocks[block_idx].normalization_scale
                ).unsafe_origin_cast[MutAnyOrigin]()
            if field == 1:
                return Pointer(
                    to=self.blocks[block_idx].up_projection_weight
                ).unsafe_origin_cast[MutAnyOrigin]()
            if field == 2:
                return Pointer(
                    to=self.blocks[block_idx].gate_projection_weight
                ).unsafe_origin_cast[MutAnyOrigin]()
            return Pointer(
                to=self.blocks[block_idx].down_projection_weight
            ).unsafe_origin_cast[MutAnyOrigin]()
        if index == block_end:
            return Pointer(
                to=self.final_normalization_scale
            ).unsafe_origin_cast[MutAnyOrigin]()
        if index == block_end + 1:
            return Pointer(to=self.output_projection_weight).unsafe_origin_cast[
                MutAnyOrigin
            ]()
        if index == block_end + 2 and len(self.output_bias) == 1:
            return Pointer(to=self.output_bias[0]).unsafe_origin_cast[
                MutAnyOrigin
            ]()
        raise Error("model_parameters:slot_index_out_of_range")


def _upload_named_master[
    Backend: ComputeBackend
](
    backend: Backend,
    source: InitializedEngine,
    canonical_name: String,
    expected_count: Int,
) raises ModelExecutionFailure -> Backend.F32:
    var values = _source_fp32_values(source, canonical_name, expected_count)
    try:
        return backend.upload_f32(values)
    except error:
        raise ModelExecutionFailure.execution(String(error))


def _validate_parameter_inventory(
    source: InitializedEngine, model: ModelConfiguration
) raises ModelExecutionFailure:
    """Authenticate the complete ordered GRAPH-001 descriptor inventory."""

    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except _:
        raise ModelExecutionFailure.execution(
            "model_parameters:parameter_inventory_mismatch"
        )
    var expected_count = plan.descriptor_count()
    if expected_count < 0 or source.parameter_count() != UInt64(expected_count):
        raise ModelExecutionFailure.execution(
            "model_parameters:parameter_inventory_mismatch"
        )
    for parameter_index in range(Int(expected_count)):
        var descriptor: ParameterShapeDescriptor
        var expected_dimensions: List[UInt64]
        try:
            descriptor = plan.descriptor_at(Int64(parameter_index))
            expected_dimensions = descriptor.shape().dimensions()
        except _:
            raise ModelExecutionFailure.execution(
                "model_parameters:parameter_inventory_mismatch"
            )
        var observed_name: String
        var observed_dimensions: List[UInt64]
        try:
            observed_name = source.parameter_name_at(UInt64(parameter_index))
            observed_dimensions = source.parameter_shape_at(
                UInt64(parameter_index)
            )
        except _:
            raise ModelExecutionFailure.execution(
                "model_parameters:parameter_source_unavailable"
            )
        if (
            observed_name != descriptor.canonical_name()
            or observed_dimensions != expected_dimensions
        ):
            raise ModelExecutionFailure.execution(
                "model_parameters:parameter_inventory_mismatch"
            )


def load_master_parameters[
    Backend: ComputeBackend
](
    backend: Backend, source: InitializedEngine
) raises ModelExecutionFailure -> ModelParameters[Backend.F32]:
    """Upload authenticated FP32 master parameters into one backend owner."""

    var model = source.model_configuration()
    _validate_parameter_inventory(source, model)
    var input_width = Int(model.input_width())
    var model_width = Int(model.model_width())
    var intermediate_width = Int(model.intermediate_width())
    var output_width = Int(model.output_width())
    var input_w = _upload_named_master(
        backend,
        source,
        "input_projection.weight",
        _checked_extent(model_width, input_width),
    )
    var up_count = _checked_extent(intermediate_width, model_width)
    var down_count = _checked_extent(model_width, intermediate_width)
    var block_count = Int(model.block_count())
    var blocks = List[ModelBlockParameters[Backend.F32]](capacity=block_count)
    for index in range(block_count):
        var block_number = Int32(index)
        var scale = _upload_named_master(
            backend,
            source,
            _block_parameter_name(block_number, "normalization_scale"),
            model_width,
        )
        var up = _upload_named_master(
            backend,
            source,
            _block_parameter_name(block_number, "up_projection.weight"),
            up_count,
        )
        var gate = _upload_named_master(
            backend,
            source,
            _block_parameter_name(block_number, "gate_projection.weight"),
            up_count,
        )
        var down = _upload_named_master(
            backend,
            source,
            _block_parameter_name(block_number, "down_projection.weight"),
            down_count,
        )
        blocks.append(
            ModelBlockParameters[Backend.F32](scale^, up^, gate^, down^)
        )
    var final_scale = _upload_named_master(
        backend, source, "final_normalization.normalization_scale", model_width
    )
    var output_w = _upload_named_master(
        backend,
        source,
        "output_projection.weight",
        _checked_extent(output_width, model_width),
    )
    var output_bias = List[Backend.F32](capacity=1)
    if model.output_bias():
        output_bias.append(
            _upload_named_master(
                backend, source, "output_projection.bias", output_width
            )
        )
    return ModelParameters[Backend.F32](
        input_w^, blocks^, final_scale^, output_w^, output_bias^
    )


def _prepare_slot[
    Backend: ComputeBackend
](
    mut backend: Backend, mut src: Backend.F32, mut status: Backend.I32
) raises -> Backend.Compute:
    var dst = backend.alloc_compute(src.length())
    backend.prepare_compute_from_f32(src, dst, status)
    return dst^


def prepare_compute_parameters[
    Backend: ComputeBackend
](
    mut backend: Backend,
    mut masters: ModelParameters[Backend.F32],
    has_output_bias: Bool,
    mut status: Backend.I32,
) raises -> ModelParameters[Backend.Compute]:
    """Round/prepare FP32 master buffers into the backend compute dtype once."""

    var input_w = _prepare_slot(
        backend, masters.input_projection_weight, status
    )
    var blocks = List[ModelBlockParameters[Backend.Compute]](
        capacity=len(masters.blocks)
    )
    for index in range(len(masters.blocks)):
        var scale = _prepare_slot(
            backend, masters.blocks[index].normalization_scale, status
        )
        var up = _prepare_slot(
            backend, masters.blocks[index].up_projection_weight, status
        )
        var gate = _prepare_slot(
            backend, masters.blocks[index].gate_projection_weight, status
        )
        var down = _prepare_slot(
            backend, masters.blocks[index].down_projection_weight, status
        )
        blocks.append(
            ModelBlockParameters[Backend.Compute](scale^, up^, gate^, down^)
        )
    var final_scale = _prepare_slot(
        backend, masters.final_normalization_scale, status
    )
    var output_w = _prepare_slot(
        backend, masters.output_projection_weight, status
    )
    var output_bias = List[Backend.Compute](capacity=1)
    if has_output_bias:
        output_bias.append(
            _prepare_slot(backend, masters.output_bias[0], status)
        )
    return ModelParameters[Backend.Compute](
        input_w^, blocks^, final_scale^, output_w^, output_bias^
    )


def rebuild_model_parameters[
    Buf: DeviceBufferSlot
](
    var slots: List[Buf], block_count: Int, has_output_bias: Bool
) raises -> ModelParameters[Buf]:
    """Reassemble canonical-order parameter slots into ModelParameters."""
    var expected = 3 + 4 * block_count + (1 if has_output_bias else 0)
    if len(slots) != expected:
        raise Error("model_parameters:slot_inventory_mismatch")
    var output_bias = List[Buf](capacity=1)
    if has_output_bias:
        output_bias.append(slots.pop())
    var output_w = slots.pop()
    var final_scale = slots.pop()
    var rev_blocks = List[ModelBlockParameters[Buf]](capacity=block_count)
    for _ in range(block_count):
        var down = slots.pop()
        var gate = slots.pop()
        var up = slots.pop()
        var scale = slots.pop()
        rev_blocks.append(ModelBlockParameters[Buf](scale^, up^, gate^, down^))
    var input_w = slots.pop()
    var blocks = List[ModelBlockParameters[Buf]](capacity=block_count)
    while len(rev_blocks) != 0:
        blocks.append(rev_blocks.pop())
    return ModelParameters[Buf](
        input_w^, blocks^, final_scale^, output_w^, output_bias^
    )


@fieldwise_init
struct ParameterFingerprintTemplate(Movable):
    """Canonical parameter fingerprint template bytes and slot byte offsets."""

    var bytes: List[UInt8]
    var offsets: List[Int]


def build_parameter_fingerprint_template(
    model: ModelConfiguration,
) raises -> ParameterFingerprintTemplate:
    """Build exact canonical `name NUL dims NUL fp32-bytes` framing template."""
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except _:
        raise Error("model_parameters:fingerprint_plan_refused")
    var count = Int(plan.descriptor_count())
    var template = List[UInt8]()
    var offsets = List[Int](capacity=count)
    for idx in range(count):
        var descriptor: ParameterShapeDescriptor
        var dims: List[UInt64]
        var elem_count: UInt64
        try:
            descriptor = plan.descriptor_at(Int64(idx))
            dims = descriptor.shape().dimensions()
            elem_count = descriptor.shape().checked_element_count()
        except _:
            raise Error("model_parameters:fingerprint_descriptor_refused")
        for byte in descriptor.canonical_name().as_bytes():
            template.append(byte)
        template.append(0)
        for dim_idx in range(len(dims)):
            if dim_idx != 0:
                template.append(UInt8(ord(",")))
            for byte in String(dims[dim_idx]).as_bytes():
                template.append(byte)
        template.append(0)
        offsets.append(len(template))
        var byte_count = elem_count * UInt64(4)
        if UInt64(len(template)) > UInt64(Int32.MAX) - byte_count:
            raise Error("model_parameters:fingerprint_extent_overflow")
        for _ in range(Int(byte_count)):
            template.append(0)
    return ParameterFingerprintTemplate(template^, offsets^)


def capture_terminal_model_parameters[
    Backend: ComputeBackend
](
    mut backend: Backend,
    model: ModelConfiguration,
    mut masters: ModelParameters[Backend.F32],
    generation: String,
    expected_fingerprint: String,
    known_seed: Optional[UInt64],
) raises -> InitializedEngine:
    """Download master FP32 parameter bytes and authenticate terminal snapshot."""
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except _:
        raise Error("model_checkpoint:parameter_plan_refused")
    var fp32: ElementDataType
    try:
        fp32 = ElementDataType.from_identifier("fp32")
    except _:
        raise Error("model_checkpoint:parameter_dtype_refused")
    var count = Int(plan.descriptor_count())
    if count != masters.slot_count():
        raise Error("model_checkpoint:parameter_inventory_refused")
    var records = List[PortableTensorPayload](capacity=count)
    for idx in range(count):
        var name: String
        var dims: List[UInt64]
        try:
            var desc = plan.descriptor_at(Int64(idx))
            name = desc.canonical_name()
            dims = desc.shape().dimensions()
        except _:
            raise Error("model_checkpoint:parameter_descriptor_refused")
        var payload = backend.download_f32_bytes(masters.slot_ptr(idx)[])
        records.append(PortableTensorPayload(name, fp32, dims, payload))
    var encoded = encode_portable_checkpoint_payload(records)
    var pack = encoded[0].copy()
    var snapshot: InitializedEngine
    try:
        snapshot = capture_parameters(
            model, pack, UInt64(len(pack)), encoded[1]
        )
    except _:
        raise Error("model_checkpoint:parameter_capture_refused")
    if snapshot.parameter_fingerprint_sha256() != expected_fingerprint:
        raise Error("model_checkpoint:parameter_fingerprint_refused")
    try:
        snapshot._parameter_registry._adopt_authenticated_generation(generation)
    except _:
        raise Error("model_checkpoint:parameter_generation_refused")
    if known_seed:
        snapshot._initialization_input = Optional(
            AuthenticatedInitializationInput(known_seed.value())
        )
    return snapshot^
