"""Existing current artifact/transaction fixtures for private MAX optimizer phases.

The configuration is a private logical test fixture, not a registered GPU route.
No capture, capability or public invocation shape is selected here.
"""

from std.memory import bitcast

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    ModelConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.engine.model_forward_port import ForwardOutputCapture
from kamerton_mojo.engine.state import dump_state
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceContinuity,
)
from kamerton_mojo.optimizer.device.device_update_authority import (
    _OptimizerDeviceUpdateAuthority,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.initialization.initialization_record import (
    encode_initialization_record,
)
from kamerton_mojo.runner.optimizer.model_trainer import (
    ModelTrainStepResult,
    ModelTrainer,
    loss_input_from_authority,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_transaction import (
    _admit_device_update_authority,
    _admit_initial_device_continuity,
)
from kamerton_mojo.runner.types import ArtifactReference
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    write_tensor_pack,
)
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.graph.graph_forward_support import _initialize
from tests.max_gpu.full_graph.max_gpu_full_graph_support import _gpu_engine
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_uint64,
)
from tests.optimizer.step.optimizer_step_support import _current
from tests.tensor_view_support import _data_type


def _phase_reference(
    name: String, bytes: List[UInt8], json: Bool = False
) raises -> ArtifactReference:
    return ArtifactReference(
        name,
        "kamerton:engine_protocol:1.0" if json else "kamerton:tensorpack:1.0",
        "application/json" if json else "application/vnd.kamerton.tensorpack.v1",
        name + (".json" if json else ".stpk"),
        String(len(bytes)),
        _sha256_hex(bytes),
    )


def _phase_tensor(
    name: String, values: List[Float32], shape: List[UInt64]
) raises -> RunnerInputPayload:
    var fp32 = _data_type("fp32")
    var payload = List[UInt8](capacity=len(values) * 4)
    for value in values:
        var bits = bitcast[DType.uint32](value)
        for byte_index in range(4):
            payload.append(UInt8(bits >> UInt32(byte_index * 8)))
    var records = List[TensorRecord]()
    var bytes: List[UInt8]
    try:
        records.append(TensorRecord(name, fp32, shape, payload))
        bytes = write_tensor_pack(
            records, ResourceBudget(UInt64.MAX, 1, UInt64.MAX)
        )
    except _:
        raise Error("unexpected_phase_tensor_encoding_refusal")
    var reference = _phase_reference(name, bytes)
    return RunnerInputPayload(reference, bytes^)


def _phase_authority(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    optimizer: OptimizerConfiguration,
    source_generation: String,
    source_count: UInt64,
    parameter_seed: UInt64,
    compute: String,
    input: List[Float32],
    target: List[Float32],
    frozen: List[UInt64],
) raises -> _OptimizerDeviceUpdateAuthority:
    var configuration = _phase_configuration(
        model, workload, optimizer, compute
    )
    var initialization = AuthenticatedInitializationInput(parameter_seed)
    var initialization_sha = _phase_initialization_sha(model, parameter_seed)
    var input_payload = _phase_tensor(
        "input",
        input,
        [UInt64(workload.batch_size()), UInt64(model.input_width())],
    )
    var target_payload = _phase_tensor(
        "target",
        target,
        [UInt64(workload.batch_size()), UInt64(model.output_width())],
    )
    var freeze_text = String('{"frozen_cohort_ordinals":[')
    for index in range(len(frozen)):
        if index != 0:
            freeze_text += ","
        freeze_text += '"' + String(frozen[index]) + '"'
    freeze_text += "]}"
    var freeze_bytes = List[UInt8]()
    for byte in freeze_text.as_bytes():
        freeze_bytes.append(byte)
    var freeze_reference = _phase_reference(
        "freeze_selection", freeze_bytes, True
    )
    var freeze_payload = RunnerInputPayload(freeze_reference, freeze_bytes^)
    try:
        return _admit_device_update_authority(
            configuration^,
            source_generation,
            source_count,
            initialization_sha,
            initialization,
            input_payload,
            target_payload,
            freeze_payload,
        )
    except error:
        raise Error("unexpected_phase_authority_refusal:" + error.message())


def _phase_initialization_sha(
    model: ModelConfiguration, parameter_seed: UInt64
) raises -> String:
    var initialization = AuthenticatedInitializationInput(parameter_seed)
    var initial = _initialize(model, parameter_seed)
    var initial_bytes: List[UInt8]
    try:
        initial_bytes = dump_state(initial).bytes()
    except _:
        raise Error("unexpected_phase_initialization_dump_refusal")
    var initial_reference = _phase_reference(
        "initial_parameters", initial_bytes
    )
    var initialization_record: List[UInt8]
    try:
        initialization_record = encode_initialization_record(
            model,
            initialization,
            initial.parameter_generation_id(),
            initial_reference,
            Optional[ArtifactReference](),
        )
    except _:
        raise Error("unexpected_phase_initialization_record_refusal")
    return _sha256_hex(initialization_record)


def _phase_configuration(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    optimizer: OptimizerConfiguration,
    compute: String,
) raises -> ConfigurationRecord:
    var execution = _execution(compute)
    try:
        return ConfigurationRecord(
            "kamerton:configuration:1.0",
            model,
            Optional[WorkloadConfiguration](workload),
            Optional[OptimizerConfiguration](optimizer),
            execution^,
        )
    except _:
        raise Error("unexpected_phase_configuration_refusal")


def _gpu_trainer[
    dtype: DType
](
    var source: InitializedEngine,
    workload: WorkloadConfiguration,
    optimizer: OptimizerConfiguration,
) raises -> ModelTrainer[MaxGpuOptimizerOps[dtype]]:
    var model = source.model_configuration()
    var compute = String("bf16") if dtype == DType.bfloat16 else String("fp32")
    var configuration = _phase_configuration(
        model, workload, optimizer, compute
    )
    var engine = _gpu_engine[dtype](source, workload)
    var seed = source._initialization_input.value().parameter_seed()
    var param_source = _EngineParameterSource(source^)
    var candidate = _current(model, param_source, optimizer)
    var init_sha = _phase_initialization_sha(model, seed)
    candidate._neuron_reset_generation_ledger._initialization_event_identity_sha256 = (
        init_sha
    )
    var continuity: _OptimizerDeviceContinuity
    try:
        continuity = _admit_initial_device_continuity(
            configuration,
            param_source,
            init_sha,
            AuthenticatedInitializationInput(seed),
        )
    except error:
        raise Error("trainer_fixture_continuity_refused:" + error.identifier())
    return ModelTrainer[MaxGpuOptimizerOps[dtype]](
        engine^,
        MaxGpuOptimizerOps[dtype](),
        param_source,
        configuration,
        candidate,
        continuity,
    )


def _trainer_authority[
    dtype: DType
](
    mut trainer: ModelTrainer[MaxGpuOptimizerOps[dtype]],
    input: List[Float32],
    target: List[Float32],
    frozen: List[UInt64] = List[UInt64](),
) raises -> _OptimizerDeviceUpdateAuthority:
    var count = _device_uint64(
        trainer.engine._backend._state.context,
        trainer.buffers.update_count.buf,
    )
    return _phase_authority(
        trainer.engine.model_configuration(),
        trainer.engine.workload_configuration(),
        trainer.resident_state.configuration,
        trainer.parameter_generation_id(),
        count,
        trainer.engine.parameter_seed(),
        trainer.storage_dtype_identifier(),
        input,
        target,
        frozen,
    )


def _trainer_step[
    dtype: DType
](
    mut trainer: ModelTrainer[MaxGpuOptimizerOps[dtype]],
    input: List[Float32],
    target: List[Float32],
    batch: String,
    frozen: List[UInt64] = List[UInt64](),
) raises -> ModelTrainStepResult:
    var authority = _trainer_authority(trainer, input, target, frozen)
    try:
        var loss_in = loss_input_from_authority(
            trainer.engine.workload_configuration(), authority
        )
        return trainer.execute_resident_train_step(
            authority, loss_in, batch, ForwardOutputCapture.omit()
        )
    except error:
        raise Error(error.message())
