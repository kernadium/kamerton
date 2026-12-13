"""Only the declared graph selftest residual observations, not public inspect."""

from std.collections import List

from kamerton_mojo.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.data_type import ElementDataType
from kamerton_mojo.engine.device_backend import ComputeBackend
from kamerton_mojo.engine.initialization import InitializedEngine
from kamerton_mojo.engine.model_backward_result import ModelBackwardResult
from kamerton_mojo.engine.model_engine import (
    ForwardOutputCapture,
    ModelEngine,
    ModelLossInput,
)
from kamerton_mojo.engine.model_forward_cache import ModelForwardCache
from kamerton_mojo.engine.portable.portable_tensor_payload import (
    PortableTensorPayload,
    _tensor_pack_records,
)
from kamerton_mojo.tensorpack import ResourceBudget, write_tensor_pack


def model_selftest_record(
    name: String,
    dtype: String,
    shape: List[UInt64],
    bits: List[UInt64],
) raises -> PortableTensorPayload:
    var width = 2 if dtype == "bf16" else 4
    var payload = List[UInt8](capacity=len(bits) * width)
    for word in bits:
        if word > (UInt64(65535) if width == 2 else UInt64(UInt32.MAX)):
            raise Error("model_selftest:stored_word_extent_refused")
        for byte in range(width):
            payload.append(UInt8(word >> UInt64(8 * byte)))
    var data_type: ElementDataType
    try:
        data_type = ElementDataType.from_identifier(dtype)
    except _:
        raise Error("model_selftest:dtype_refused")
    try:
        return PortableTensorPayload(name, data_type, shape, payload)
    except _:
        raise Error("model_selftest:record_refused")


def _padded_block_prefix(index: Int) -> String:
    var ordinal = String(index)
    while len(ordinal.as_bytes()) < 8:
        ordinal = "0" + ordinal
    return "blocks." + ordinal + "."


def _append_compute_record[
    Backend: ComputeBackend
](
    mut backend: Backend,
    mut records: List[PortableTensorPayload],
    name: String,
    dtype_name: String,
    shape: List[UInt64],
    mut values: Backend.Compute,
) raises:
    var bits = backend.download_compute_bits(values)
    records.append(model_selftest_record(name, dtype_name, shape, bits))


@fieldwise_init
struct _SelftestCacheLayout(Movable):
    var dtype_name: String
    var block_count: Int
    var model_shape: List[UInt64]


def _selftest_cache_layout[
    Backend: ComputeBackend
](engine: ModelEngine[Backend]) raises -> _SelftestCacheLayout:
    if not engine.has_forward_cache():
        raise Error("model_selftest:forward_cache_missing")
    var batch = UInt64(engine.workload_configuration().batch_size())
    var model = engine.model_configuration()
    return _SelftestCacheLayout(
        engine.storage_dtype_identifier(),
        Int(model.block_count()),
        [batch, UInt64(model.model_width())],
    )


def _append_block_residual_record[
    Backend: ComputeBackend
](
    mut backend: Backend,
    mut cache: ModelForwardCache[Backend],
    mut records: List[PortableTensorPayload],
    index: Int,
    layout: _SelftestCacheLayout,
) raises:
    var name = _padded_block_prefix(index) + "next_residual_stream"
    if index + 1 < len(cache.blocks):
        _append_compute_record(
            backend,
            records,
            name,
            layout.dtype_name,
            layout.model_shape,
            cache.blocks[index + 1].normalization.residual_stream,
        )
        return
    _append_compute_record(
        backend,
        records,
        name,
        layout.dtype_name,
        layout.model_shape,
        cache.final_normalization.residual_stream,
    )


def capture_model_selftest_residual_records[
    Backend: ComputeBackend
](mut engine: ModelEngine[Backend]) raises -> List[PortableTensorPayload]:
    """Capture canonical block residual-stream records from ModelEngine's cache."""
    var layout = _selftest_cache_layout(engine)
    ref cache = engine._forward_cache.value()
    var records = List[PortableTensorPayload]()
    for index in range(layout.block_count):
        _append_block_residual_record(
            engine._backend, cache, records, index, layout
        )
    return records^


@fieldwise_init
struct _ModelGraphSelftestEvidence(Movable):
    var forward_bytes: List[UInt8]
    var backward_bytes: List[UInt8]


def _model_selftest_pack(
    records: List[PortableTensorPayload],
) raises -> List[UInt8]:
    var decoded = _tensor_pack_records(records)
    try:
        return write_tensor_pack(
            decoded,
            ResourceBudget(UInt64.MAX, UInt32(len(decoded)), UInt64.MAX),
        )
    except _:
        raise Error("selftest_graph_pack_encoding_failed")


def _append_model_selftest_reverse(
    mut backward_records: List[PortableTensorPayload],
    reverse: ModelBackwardResult,
    workload: WorkloadConfiguration,
    model: ModelConfiguration,
    numeric_mode: String,
) raises:
    backward_records.append(
        model_selftest_record("loss", "fp32", [], reverse.loss_bits)
    )
    backward_records.append(
        model_selftest_record(
            "input_gradient",
            numeric_mode,
            [UInt64(workload.batch_size()), UInt64(model.input_width())],
            reverse.input_gradient_bits,
        )
    )
    for index in range(len(reverse.gradients)):
        ref grad = reverse.gradients[index]
        backward_records.append(
            model_selftest_record(
                grad.canonical_name,
                "fp32",
                grad.dimensions,
                grad.storage_bits,
            )
        )


def execute_model_graph_evidence[
    Backend: ComputeBackend,
    CaptureForward: def(mut ModelEngine[Backend]) raises -> List[
        PortableTensorPayload
    ],
](
    var backend: Backend,
    source: InitializedEngine,
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    input_values: List[Float32],
    target_values: List[Float32],
    target_classes: List[UInt32],
    output_name: String,
    numeric_mode: String,
    batch: String,
    capture_forward: CaptureForward,
) raises -> _ModelGraphSelftestEvidence:
    var loss_in = ModelLossInput.mse(
        target_values.copy()
    ) if workload.matches_loss_identity(
        "mean_squared_error"
    ) else ModelLossInput.cross_entropy(
        target_classes.copy()
    )
    var engine: ModelEngine[Backend]
    var fwd_bits: List[UInt64]
    try:
        engine = ModelEngine[Backend](backend^, source, workload)
        var fwd = engine.execute_forward(
            input_values, batch, loss_in, ForwardOutputCapture.capture()
        )
        fwd_bits = fwd.output_bits.copy()
    except error:
        raise Error(error.message())
    var records = capture_forward(engine)
    records.append(
        model_selftest_record(
            output_name,
            numeric_mode,
            [UInt64(workload.batch_size()), UInt64(model.output_width())],
            fwd_bits,
        )
    )
    var forward_bytes = _model_selftest_pack(records)
    var reverse: ModelBackwardResult
    try:
        reverse = engine.execute_backward(batch)
    except error:
        raise Error(error.message())
    var backward_records = List[PortableTensorPayload]()
    _append_model_selftest_reverse(
        backward_records, reverse, workload, model, numeric_mode
    )
    return _ModelGraphSelftestEvidence(
        forward_bytes^, _model_selftest_pack(backward_records)
    )
