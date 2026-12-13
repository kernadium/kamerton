"""Device-generic activation cache restoration with zero forward replay."""

from std.collections import List

from kamerton_mojo.configuration import ModelConfiguration
from kamerton_mojo.engine.device_backend import (
    ComputeBackend,
    ModelForwardGeometry,
)
from kamerton_mojo.engine.model_forward_cache import (
    ModelBlockCache,
    ModelForwardCache,
    ModelLossCache,
    ModelNormCache,
)
from kamerton_mojo.engine.model_parameters import (
    ModelBlockParameters,
    ModelParameters,
    _block_parameter_name,
    _checked_extent,
)
from kamerton_mojo.engine.portable.portable_tensor_payload import (
    PortableTensorPayload,
)


def _find_record_index(
    records: List[PortableTensorPayload],
    name: String,
    expected_dtype: String,
    expected_count: Int,
) raises -> Int:
    for idx in range(len(records)):
        if records[idx].name() == name:
            if records[idx].element_data_type().identifier() != expected_dtype:
                raise Error("model_cache:record_dtype_mismatch")
            if Int(records[idx].element_count()) != expected_count:
                raise Error("model_cache:record_extent_mismatch")
            return idx
    raise Error("model_cache:missing_record:" + name)


def _upload_compute_record[
    Backend: ComputeBackend
](
    backend: Backend,
    records: List[PortableTensorPayload],
    name: String,
    expected_count: Int,
) raises -> Backend.Compute:
    var idx = _find_record_index(
        records, name, backend.storage_dtype_identifier(), expected_count
    )
    return backend.upload_compute_bytes(records[idx].payload(), expected_count)


def _upload_f32_record[
    Backend: ComputeBackend
](
    backend: Backend,
    records: List[PortableTensorPayload],
    name: String,
    expected_count: Int,
) raises -> Backend.F32:
    var idx = _find_record_index(records, name, "fp32", expected_count)
    return backend.upload_f32_bytes(records[idx].payload(), expected_count)


def _restore_norm_cache[
    Backend: ComputeBackend
](
    backend: Backend,
    records: List[PortableTensorPayload],
    geometry: ModelForwardGeometry,
    prefix: String,
    residual_role: String,
) raises -> ModelNormCache[Backend]:
    var residual_count = geometry.residual_count()
    var residual = _upload_compute_record(
        backend, records, residual_role, residual_count
    )
    var mean_sq = _upload_f32_record(
        backend, records, prefix + ".mean_square", geometry.batch_size
    )
    var inv_rms = _upload_f32_record(
        backend,
        records,
        prefix + ".inverse_root_mean_square",
        geometry.batch_size,
    )
    var normalized = _upload_compute_record(
        backend, records, prefix + ".normalized", residual_count
    )
    return ModelNormCache[Backend](residual^, mean_sq^, inv_rms^, normalized^)


def _restore_block_compute_parameters[
    Backend: ComputeBackend
](
    backend: Backend,
    records: List[PortableTensorPayload],
    block_number: Int32,
    scale_count: Int,
    up_w_count: Int,
    down_w_count: Int,
) raises -> ModelBlockParameters[Backend.Compute]:
    var scale = _upload_compute_record(
        backend,
        records,
        "parameters."
        + _block_parameter_name(block_number, "normalization_scale"),
        scale_count,
    )
    var up = _upload_compute_record(
        backend,
        records,
        "parameters."
        + _block_parameter_name(block_number, "up_projection.weight"),
        up_w_count,
    )
    var gate = _upload_compute_record(
        backend,
        records,
        "parameters."
        + _block_parameter_name(block_number, "gate_projection.weight"),
        up_w_count,
    )
    var down = _upload_compute_record(
        backend,
        records,
        "parameters."
        + _block_parameter_name(block_number, "down_projection.weight"),
        down_w_count,
    )
    return ModelBlockParameters[Backend.Compute](scale^, up^, gate^, down^)


def restore_cached_compute_parameters[
    Backend: ComputeBackend
](
    backend: Backend,
    model: ModelConfiguration,
    records: List[PortableTensorPayload],
) raises -> ModelParameters[Backend.Compute]:
    """Upload the cache-bound compute parameters without re-rounding masters."""
    var input_w_count = _checked_extent(
        Int(model.model_width()), Int(model.input_width())
    )
    var scale_count = Int(model.model_width())
    var up_w_count = _checked_extent(
        Int(model.intermediate_width()), Int(model.model_width())
    )
    var down_w_count = _checked_extent(
        Int(model.model_width()), Int(model.intermediate_width())
    )
    var out_w_count = _checked_extent(
        Int(model.output_width()), Int(model.model_width())
    )
    var input_w = _upload_compute_record(
        backend, records, "parameters.input_projection.weight", input_w_count
    )
    var block_count = Int(model.block_count())
    var blocks = List[ModelBlockParameters[Backend.Compute]](
        capacity=block_count
    )
    for index in range(block_count):
        blocks.append(
            _restore_block_compute_parameters(
                backend,
                records,
                Int32(index),
                scale_count,
                up_w_count,
                down_w_count,
            )
        )
    var final_scale = _upload_compute_record(
        backend,
        records,
        "parameters.final_normalization.normalization_scale",
        scale_count,
    )
    var output_w = _upload_compute_record(
        backend, records, "parameters.output_projection.weight", out_w_count
    )
    var output_bias = List[Backend.Compute](capacity=1)
    if model.output_bias():
        output_bias.append(
            _upload_compute_record(
                backend,
                records,
                "parameters.output_projection.bias",
                Int(model.output_width()),
            )
        )
    return ModelParameters[Backend.Compute](
        input_w^, blocks^, final_scale^, output_w^, output_bias^
    )


def restore_model_forward_cache[
    Backend: ComputeBackend
](
    backend: Backend,
    model: ModelConfiguration,
    geometry: ModelForwardGeometry,
    records: List[PortableTensorPayload],
    parameter_generation_id: String,
    batch_identity: String,
    var loss_cache: ModelLossCache[Backend],
) raises -> ModelForwardCache[Backend]:
    """Upload preauthenticated activation-cache buffers with zero forward replay."""
    var restored_params = restore_cached_compute_parameters(
        backend, model, records
    )
    var input_compute = _upload_compute_record(
        backend, records, "input", geometry.input_count()
    )
    var block_count = Int(model.block_count())
    var inter_count = geometry.intermediate_count()
    var blocks = List[ModelBlockCache[Backend]](capacity=block_count)
    for index in range(block_count):
        var block_number = Int32(index)
        var residual_role = (
            "input_projection" if index
            == 0 else _block_parameter_name(Int32(index - 1), "residual_stream")
        )
        var norm = _restore_norm_cache(
            backend,
            records,
            geometry,
            _block_parameter_name(block_number, "normalization"),
            residual_role,
        )
        var up = _upload_compute_record(
            backend,
            records,
            _block_parameter_name(block_number, "up_projection"),
            inter_count,
        )
        var gate = _upload_compute_record(
            backend,
            records,
            _block_parameter_name(block_number, "gate_projection"),
            inter_count,
        )
        var gated = _upload_compute_record(
            backend,
            records,
            _block_parameter_name(block_number, "gated_activation"),
            inter_count,
        )
        blocks.append(ModelBlockCache[Backend](norm^, up^, gate^, gated^))
    var final_norm = _restore_norm_cache(
        backend,
        records,
        geometry,
        "final_normalization",
        _block_parameter_name(Int32(block_count - 1), "residual_stream"),
    )
    var output = _upload_compute_record(
        backend, records, "output", geometry.output_count()
    )
    return ModelForwardCache[Backend](
        parameter_generation_id,
        batch_identity,
        input_compute^,
        blocks^,
        final_norm^,
        output^,
        loss_cache^,
        Optional(restored_params^),
    )
