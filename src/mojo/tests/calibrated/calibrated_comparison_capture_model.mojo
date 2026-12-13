"""Device-generic calibrated graph and optimizer capture over ModelEngine/ModelTrainer."""

from std.collections import List
from std.memory import bitcast

from kamerton_mojo.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerOps,
)
from kamerton_mojo.engine.device_backend import ComputeBackend
from kamerton_mojo.engine.model_engine import ModelEngine
from kamerton_mojo.engine.model_selftest_capture import (
    _ModelGraphSelftestEvidence,
    _append_block_residual_record,
    _append_compute_record,
    _padded_block_prefix,
    _selftest_cache_layout,
    capture_model_selftest_residual_records,
    execute_model_graph_evidence,
)
from kamerton_mojo.engine.portable.portable_tensor_payload import (
    PortableTensorPayload,
)
from kamerton_mojo.runner.native.native_paths import absolute_path, native_cwd
from kamerton_mojo.runner.native.native_publication import NativeArtifactWriter
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.selftest.selftest_optimizer import (
    _JoinedModelOptimizerFixture,
    execute_and_publish_model_optimizer_step,
)
from kamerton_mojo.runner.selftest.selftest_optimizer_fixture import (
    _PreparedOptimizerFixture,
)
from kamerton_mojo.runner.types import RunnerJsonValue
from tests.calibrated.calibrated_comparison_capture_support import (
    _CalibratedGraphInputs,
    _calibrated_output_name,
    _load_graph_phase_inputs,
    _load_optimizer_phase_fixture,
    _parse_capture_cli,
    _publish_graph_artifacts,
    _publish_optimizer_artifacts,
    _run_calibrated_suite,
)


@fieldwise_init
struct _DecodedInputAndTarget(Movable):
    var input_values: List[Float32]
    var target_values: List[Float32]
    var target_classes: List[UInt32]


def _unpack_input_and_target(
    workload: WorkloadConfiguration,
    input_bits: List[UInt64],
    target_bits: List[UInt64],
) raises -> _DecodedInputAndTarget:
    var input_values = List[Float32]()
    var target_values = List[Float32]()
    var target_classes = List[UInt32]()
    for bits in input_bits:
        input_values.append(bitcast[DType.float32](UInt32(bits)))
    if workload.matches_loss_identity("mean_squared_error"):
        for bits in target_bits:
            target_values.append(bitcast[DType.float32](UInt32(bits)))
    elif workload.matches_loss_identity("softmax_cross_entropy"):
        for bits in target_bits:
            target_classes.append(UInt32(bits))
    else:
        raise Error("calibrated_unsupported_loss_identity")
    return _DecodedInputAndTarget(
        input_values^, target_values^, target_classes^
    )


def _capture_calibrated_diagnostic_records[
    Backend: ComputeBackend
](mut engine: ModelEngine[Backend]) raises -> List[PortableTensorPayload]:
    """Capture residual plus adversarial diagnostic records from ModelEngine's cache."""
    var layout = _selftest_cache_layout(engine)
    var batch = UInt64(engine.workload_configuration().batch_size())
    var intermediate_shape: List[UInt64] = [
        batch,
        UInt64(engine.model_configuration().intermediate_width()),
    ]
    ref cache = engine._forward_cache.value()
    var records = List[PortableTensorPayload]()
    for index in range(layout.block_count):
        var prefix = _padded_block_prefix(index)
        _append_compute_record(
            engine._backend,
            records,
            prefix + "normalized",
            layout.dtype_name,
            layout.model_shape,
            cache.blocks[index].normalization.normalized,
        )
        _append_compute_record(
            engine._backend,
            records,
            prefix + "gate_projection",
            layout.dtype_name,
            intermediate_shape,
            cache.blocks[index].gate_projection,
        )
        _append_block_residual_record(
            engine._backend, cache, records, index, layout
        )
    _append_compute_record(
        engine._backend,
        records,
        "final_normalization",
        layout.dtype_name,
        layout.model_shape,
        cache.final_normalization.normalized,
    )
    return records^


def execute_calibrated_model_graph_phase[
    Backend: ComputeBackend
](
    var backend: Backend,
    inputs: _CalibratedGraphInputs,
    output_name: String,
    roster_id: String,
    mode: String,
    batch: String,
) raises -> _ModelGraphSelftestEvidence:
    var model = inputs.configuration.model_configuration()
    var workload = inputs.configuration._workload.value()
    var decoded = _unpack_input_and_target(
        workload, inputs.input.storage_bits(), inputs.target.storage_bits()
    )
    if roster_id == "1-adv":
        return execute_model_graph_evidence(
            backend^,
            inputs.engine,
            model,
            workload,
            decoded.input_values,
            decoded.target_values,
            decoded.target_classes,
            output_name,
            mode,
            batch,
            _capture_calibrated_diagnostic_records[Backend],
        )
    return execute_model_graph_evidence(
        backend^,
        inputs.engine,
        model,
        workload,
        decoded.input_values,
        decoded.target_values,
        decoded.target_classes,
        output_name,
        mode,
        batch,
        capture_model_selftest_residual_records[Backend],
    )


def capture_calibrated_model_graph_phase[
    Backend: ComputeBackend
](
    mut writer: NativeArtifactWriter,
    directory: String,
    roster_id: String,
    phase: String,
    mode: String,
    batch_prefix: String,
    inputs: _CalibratedGraphInputs,
    var backend: Backend,
    refusal_prefix: String,
) raises OperationFailure:
    var workload = inputs.configuration._workload.value()
    var output_name = _calibrated_output_name(workload)
    var batch = (
        "calibrated-"
        + batch_prefix
        + "-"
        + mode
        + "-"
        + roster_id
        + "-"
        + phase
    )
    var forward_bytes: List[UInt8]
    var backward_bytes: List[UInt8]
    try:
        var evidence = execute_calibrated_model_graph_phase(
            backend^, inputs, output_name, roster_id, mode, batch
        )
        forward_bytes = evidence.forward_bytes.copy()
        backward_bytes = evidence.backward_bytes.copy()
    except error:
        raise _io(refusal_prefix + "_execution_refused:" + String(error))
    _publish_graph_artifacts(
        writer,
        directory,
        mode,
        roster_id,
        phase,
        forward_bytes^,
        backward_bytes^,
    )


def execute_calibrated_model_optimizer_phase[
    Ops: ModelOptimizerOps
](
    mut writer: NativeArtifactWriter,
    directory: String,
    roster_id: String,
    mode: String,
    prepared: _PreparedOptimizerFixture,
    mut joined: _JoinedModelOptimizerFixture[Ops],
    refusal_prefix: String,
) raises OperationFailure:
    var saved = execute_and_publish_model_optimizer_step(
        joined,
        prepared,
        refusal_prefix,
        refusal_prefix + "_generation_mismatch",
    )
    _publish_optimizer_artifacts(
        writer,
        directory,
        mode,
        roster_id,
        prepared.prefix,
        saved.parameters.bytes(),
        saved.optimizer.descriptor_bytes(),
        saved.optimizer.state_tensorpack_bytes(),
        saved.optimizer.neuron_reset_generation_ledger_bytes(),
    )


trait CalibratedCaptureTarget:
    """Backend factory trait for CPU and MAX GPU calibrated capture binaries."""

    comptime F32Backend: ComputeBackend
    comptime BF16Backend: ComputeBackend
    comptime F32Ops: ModelOptimizerOps
    comptime BF16Ops: ModelOptimizerOps

    @staticmethod
    def suite_name() -> String:
        ...

    @staticmethod
    def batch_prefix() -> String:
        ...

    @staticmethod
    def graph_refusal_prefix() -> String:
        ...

    @staticmethod
    def optimizer_refusal_prefix() -> String:
        ...

    @staticmethod
    def mode_refusal() -> String:
        ...

    @staticmethod
    def open_bf16_backend(
        model: ModelConfiguration, workload: WorkloadConfiguration
    ) raises OperationFailure -> Self.BF16Backend:
        ...

    @staticmethod
    def open_f32_backend(
        model: ModelConfiguration, workload: WorkloadConfiguration
    ) raises OperationFailure -> Self.F32Backend:
        ...

    @staticmethod
    def open_bf16_optimizer(
        root: String,
        manifest: RunnerJsonValue,
        mut prepared: _PreparedOptimizerFixture,
    ) raises OperationFailure -> _JoinedModelOptimizerFixture[Self.BF16Ops]:
        ...

    @staticmethod
    def open_f32_optimizer(
        root: String,
        manifest: RunnerJsonValue,
        mut prepared: _PreparedOptimizerFixture,
    ) raises OperationFailure -> _JoinedModelOptimizerFixture[Self.F32Ops]:
        ...


def _capture_target_graph_phase[
    Target: CalibratedCaptureTarget
](
    mut writer: NativeArtifactWriter,
    root: String,
    directory: String,
    manifest: RunnerJsonValue,
    roster_id: String,
    phase: String,
    parameter_role: String,
    mode: String,
) raises OperationFailure:
    var inputs = _load_graph_phase_inputs(root, manifest, parameter_role, mode)
    var model = inputs.configuration.model_configuration()
    var workload = inputs.configuration._workload.value()
    if mode == "bf16":
        var backend = Target.open_bf16_backend(model, workload)
        capture_calibrated_model_graph_phase(
            writer,
            directory,
            roster_id,
            phase,
            mode,
            Target.batch_prefix(),
            inputs,
            backend^,
            Target.graph_refusal_prefix(),
        )
        return
    if mode == "fp32":
        var backend = Target.open_f32_backend(model, workload)
        capture_calibrated_model_graph_phase(
            writer,
            directory,
            roster_id,
            phase,
            mode,
            Target.batch_prefix(),
            inputs,
            backend^,
            Target.graph_refusal_prefix(),
        )
        return
    raise _io("calibrated_unsupported_numeric_mode:" + mode)


def _capture_target_optimizer_phase[
    Target: CalibratedCaptureTarget
](
    mut writer: NativeArtifactWriter,
    root: String,
    directory: String,
    manifest: RunnerJsonValue,
    roster_id: String,
    ordinal: Int,
    mode: String,
) raises OperationFailure:
    var prepared = _load_optimizer_phase_fixture(root, manifest, ordinal, mode)
    if mode == "bf16":
        var joined = Target.open_bf16_optimizer(root, manifest, prepared)
        execute_calibrated_model_optimizer_phase(
            writer,
            directory,
            roster_id,
            mode,
            prepared,
            joined,
            Target.optimizer_refusal_prefix(),
        )
        return
    if mode == "fp32":
        var joined = Target.open_f32_optimizer(root, manifest, prepared)
        execute_calibrated_model_optimizer_phase(
            writer,
            directory,
            roster_id,
            mode,
            prepared,
            joined,
            Target.optimizer_refusal_prefix(),
        )
        return
    raise _io("calibrated_unsupported_numeric_mode:" + mode)


def run_calibrated_capture_cli[Target: CalibratedCaptureTarget]() raises:
    var cli = _parse_capture_cli()
    try:
        if cli.numeric_mode != "bf16" and cli.numeric_mode != "fp32":
            raise _io(Target.mode_refusal())
        var root = native_cwd()
        var directory = absolute_path(root, cli.output_directory)
        var writer = NativeArtifactWriter(root, directory)
        _run_calibrated_suite[
            NativeArtifactWriter,
            _capture_target_graph_phase[Target],
            _capture_target_optimizer_phase[Target],
        ](writer, Target.suite_name(), root, directory, cli.numeric_mode)
    except error:
        raise Error(error.message())
