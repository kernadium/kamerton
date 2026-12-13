"""Device-generic activation cache storage and export for CPU and MAX GPU."""

from std.collections import List

from kamerton_mojo.configuration import (
    ExecutionConfiguration,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.data_type import ElementDataType
from kamerton_mojo.engine.device_backend import (
    ComputeBackend,
    ModelExecutionFailure,
)
from kamerton_mojo.engine.model_parameters import (
    ModelParameters,
    _block_parameter_name,
)
from kamerton_mojo.engine.portable.portable_payload_encoding import (
    encode_portable_max_cache_payload,
)
from kamerton_mojo.engine.portable.portable_tensor_payload import (
    PortableTensorPayload,
)


struct ModelNormCache[Backend: ComputeBackend](Movable):
    """Retained RMSNorm operands for one residual block or final normalization."""

    var residual_stream: Self.Backend.Compute
    var mean_square: Self.Backend.F32
    var inverse_rms: Self.Backend.F32
    var normalized: Self.Backend.Compute

    def __init__(
        out self,
        var residual_stream: Self.Backend.Compute,
        var mean_square: Self.Backend.F32,
        var inverse_rms: Self.Backend.F32,
        var normalized: Self.Backend.Compute,
    ):
        self.residual_stream = residual_stream^
        self.mean_square = mean_square^
        self.inverse_rms = inverse_rms^
        self.normalized = normalized^


struct ModelBlockCache[Backend: ComputeBackend](Movable):
    """Retained forward activations for one GRAPH-001 residual block."""

    var normalization: ModelNormCache[Self.Backend]
    var up_projection: Self.Backend.Compute
    var gate_projection: Self.Backend.Compute
    var gated_activation: Self.Backend.Compute

    def __init__(
        out self,
        var normalization: ModelNormCache[Self.Backend],
        var up_projection: Self.Backend.Compute,
        var gate_projection: Self.Backend.Compute,
        var gated_activation: Self.Backend.Compute,
    ):
        self.normalization = normalization^
        self.up_projection = up_projection^
        self.gate_projection = gate_projection^
        self.gated_activation = gated_activation^


struct ModelLossCache[Backend: ComputeBackend](Movable):
    """Retained loss operands for one forward pass on any ComputeBackend."""

    var loss_identity: String
    var loss: Optional[Self.Backend.F32]
    var mse_target: Optional[Self.Backend.Compute]
    var softmax_probability: Optional[Self.Backend.F32]
    var class_indices: Optional[Self.Backend.U32]

    def __init__(
        out self,
        loss_identity: String,
        var loss: Optional[Self.Backend.F32],
        var mse_target: Optional[Self.Backend.Compute],
        var softmax_probability: Optional[Self.Backend.F32],
        var class_indices: Optional[Self.Backend.U32],
    ):
        self.loss_identity = loss_identity
        self.loss = loss^
        self.mse_target = mse_target^
        self.softmax_probability = softmax_probability^
        self.class_indices = class_indices^

    @staticmethod
    def absent() -> Self:
        return Self(
            "",
            Optional[Self.Backend.F32](),
            Optional[Self.Backend.Compute](),
            Optional[Self.Backend.F32](),
            Optional[Self.Backend.U32](),
        )

    @staticmethod
    def for_mse(
        var loss: Self.Backend.F32, var target: Self.Backend.Compute
    ) -> Self:
        return Self(
            "mean_squared_error",
            Optional(loss^),
            Optional(target^),
            Optional[Self.Backend.F32](),
            Optional[Self.Backend.U32](),
        )

    @staticmethod
    def for_cross_entropy(
        var loss: Self.Backend.F32,
        var softmax_probability: Self.Backend.F32,
        var class_indices: Self.Backend.U32,
    ) -> Self:
        return Self(
            "softmax_cross_entropy",
            Optional(loss^),
            Optional[Self.Backend.Compute](),
            Optional(softmax_probability^),
            Optional(class_indices^),
        )


struct ModelForwardCache[Backend: ComputeBackend](Movable):
    """Single activation-cache owner shared across CPU, MAX GPU, FP32, and BF16."""

    var parameter_generation_id: String
    var batch_identity: String
    var input_compute: Self.Backend.Compute
    var blocks: List[ModelBlockCache[Self.Backend]]
    var final_normalization: ModelNormCache[Self.Backend]
    var output: Self.Backend.Compute
    var loss_cache: ModelLossCache[Self.Backend]
    var restored_compute_parameters: Optional[
        ModelParameters[Self.Backend.Compute]
    ]

    def __init__(
        out self,
        parameter_generation_id: String,
        batch_identity: String,
        var input_compute: Self.Backend.Compute,
        var blocks: List[ModelBlockCache[Self.Backend]],
        var final_normalization: ModelNormCache[Self.Backend],
        var output: Self.Backend.Compute,
        var loss_cache: ModelLossCache[Self.Backend],
        var restored_compute_parameters: Optional[
            ModelParameters[Self.Backend.Compute]
        ] = Optional[ModelParameters[Self.Backend.Compute]](),
    ):
        self.parameter_generation_id = parameter_generation_id
        self.batch_identity = batch_identity
        self.input_compute = input_compute^
        self.blocks = blocks^
        self.final_normalization = final_normalization^
        self.output = output^
        self.loss_cache = loss_cache^
        self.restored_compute_parameters = restored_compute_parameters^


def _append_payload(
    mut records: List[PortableTensorPayload],
    name: String,
    dtype_id: String,
    shape: List[UInt64],
    bytes: List[UInt8],
) raises:
    var element: ElementDataType
    try:
        element = ElementDataType.from_identifier(dtype_id)
    except _:
        raise Error("model_cache:record_dtype_mismatch")
    try:
        records.append(PortableTensorPayload(name, element, shape, bytes))
    except _:
        raise Error("model_cache:record_encoding_failed")


def _append_compute_record[
    Backend: ComputeBackend
](
    backend: Backend,
    mut records: List[PortableTensorPayload],
    name: String,
    shape: List[UInt64],
    mut source: Backend.Compute,
) raises:
    _append_payload(
        records,
        name,
        backend.storage_dtype_identifier(),
        shape,
        backend.download_compute_bytes(source),
    )


def _append_f32_record[
    Backend: ComputeBackend
](
    backend: Backend,
    mut records: List[PortableTensorPayload],
    name: String,
    shape: List[UInt64],
    mut source: Backend.F32,
) raises:
    _append_payload(
        records, name, "fp32", shape, backend.download_f32_bytes(source)
    )


def _append_norm_records[
    Backend: ComputeBackend
](
    backend: Backend,
    mut records: List[PortableTensorPayload],
    prefix: String,
    dimensions: List[UInt64],
    mut norm: ModelNormCache[Backend],
) raises:
    _append_compute_record(
        backend, records, prefix + ".normalized", dimensions, norm.normalized
    )
    _append_f32_record(
        backend,
        records,
        prefix + ".mean_square",
        [dimensions[0]],
        norm.mean_square,
    )
    _append_f32_record(
        backend,
        records,
        prefix + ".inverse_root_mean_square",
        [dimensions[0]],
        norm.inverse_rms,
    )


def _append_parameter_records[
    Backend: ComputeBackend
](
    backend: Backend,
    mut records: List[PortableTensorPayload],
    model: ModelConfiguration,
    mut parameters: ModelParameters[Backend.Compute],
) raises:
    var model_w = UInt64(model.model_width())
    var inter_w = UInt64(model.intermediate_width())
    _append_compute_record(
        backend,
        records,
        "parameters.input_projection.weight",
        [model_w, UInt64(model.input_width())],
        parameters.input_projection_weight,
    )
    for index in range(len(parameters.blocks)):
        var block_number = Int32(index)
        _append_compute_record(
            backend,
            records,
            "parameters."
            + _block_parameter_name(block_number, "normalization_scale"),
            [model_w],
            parameters.blocks[index].normalization_scale,
        )
        _append_compute_record(
            backend,
            records,
            "parameters."
            + _block_parameter_name(block_number, "up_projection.weight"),
            [inter_w, model_w],
            parameters.blocks[index].up_projection_weight,
        )
        _append_compute_record(
            backend,
            records,
            "parameters."
            + _block_parameter_name(block_number, "gate_projection.weight"),
            [inter_w, model_w],
            parameters.blocks[index].gate_projection_weight,
        )
        _append_compute_record(
            backend,
            records,
            "parameters."
            + _block_parameter_name(block_number, "down_projection.weight"),
            [model_w, inter_w],
            parameters.blocks[index].down_projection_weight,
        )
    _append_compute_record(
        backend,
        records,
        "parameters.final_normalization.normalization_scale",
        [model_w],
        parameters.final_normalization_scale,
    )
    _append_compute_record(
        backend,
        records,
        "parameters.output_projection.weight",
        [UInt64(model.output_width()), model_w],
        parameters.output_projection_weight,
    )
    if model.output_bias():
        _append_compute_record(
            backend,
            records,
            "parameters.output_projection.bias",
            [UInt64(model.output_width())],
            parameters.output_bias[0],
        )


def _append_block_cache_records[
    Backend: ComputeBackend
](
    backend: Backend,
    mut records: List[PortableTensorPayload],
    mut cache: ModelForwardCache[Backend],
    residual: List[UInt64],
    intermediate: List[UInt64],
    index: Int,
) raises:
    var block_number = Int32(index)
    _append_norm_records(
        backend,
        records,
        _block_parameter_name(block_number, "normalization"),
        residual,
        cache.blocks[index].normalization,
    )
    _append_compute_record(
        backend,
        records,
        _block_parameter_name(block_number, "up_projection"),
        intermediate,
        cache.blocks[index].up_projection,
    )
    _append_compute_record(
        backend,
        records,
        _block_parameter_name(block_number, "gate_projection"),
        intermediate,
        cache.blocks[index].gate_projection,
    )
    _append_compute_record(
        backend,
        records,
        _block_parameter_name(block_number, "gated_activation"),
        intermediate,
        cache.blocks[index].gated_activation,
    )
    if index + 1 < len(cache.blocks):
        _append_compute_record(
            backend,
            records,
            _block_parameter_name(block_number, "residual_stream"),
            residual,
            cache.blocks[index + 1].normalization.residual_stream,
        )
    else:
        _append_compute_record(
            backend,
            records,
            _block_parameter_name(block_number, "residual_stream"),
            residual,
            cache.final_normalization.residual_stream,
        )


def export_model_activation_cache[
    Backend: ComputeBackend
](
    backend: Backend,
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    execution: ExecutionConfiguration,
    mut parameters: ModelParameters[Backend.Compute],
    mut cache: ModelForwardCache[Backend],
    parameter_generation_id: String,
    parameter_fingerprint_sha256: String,
) raises ModelExecutionFailure -> List[UInt8]:
    """Serialize actual stored compute parameters and forward activations once."""
    var records = List[PortableTensorPayload]()
    var batch = UInt64(workload.batch_size())
    var residual: List[UInt64] = [batch, UInt64(model.model_width())]
    var intermediate: List[UInt64] = [batch, UInt64(model.intermediate_width())]
    try:
        _append_parameter_records(backend, records, model, parameters)
        _append_compute_record(
            backend,
            records,
            "input",
            [batch, UInt64(model.input_width())],
            cache.input_compute,
        )
        _append_compute_record(
            backend,
            records,
            "input_projection",
            residual,
            cache.blocks[0].normalization.residual_stream,
        )
        for index in range(len(cache.blocks)):
            _append_block_cache_records(
                backend, records, cache, residual, intermediate, index
            )
        _append_norm_records(
            backend,
            records,
            "final_normalization",
            residual,
            cache.final_normalization,
        )
        _append_compute_record(
            backend,
            records,
            "output",
            [batch, UInt64(model.output_width())],
            cache.output,
        )
        return encode_portable_max_cache_payload(
            model,
            workload,
            execution,
            records,
            parameter_generation_id,
            parameter_fingerprint_sha256,
        )
    except error:
        raise ModelExecutionFailure.execution(String(error))
