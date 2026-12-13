"""Device update, continuity, and reset authority admission for ModelTrainer."""

from std.collections import List
from std.memory import bitcast

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.optimizer import (
    OptimizerFreezeSelection,
    OptimizerParameterSource,
)
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceContinuity,
    _OptimizerDeviceResetAuthority,
    _initial_device_continuity,
)
from kamerton_mojo.optimizer.device.device_update_authority import (
    _OptimizerDeviceUpdateAuthority,
    hash_update_step_operands,
)
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.reset.reset_authority_types import (
    OptimizerResetRequest,
)
from kamerton_mojo.optimizer.reset.reset_material_types import (
    OptimizerResetMaterialResult,
)
from kamerton_mojo.optimizer.state_support.state_factory import (
    _authenticate_parameter_source,
    _plan,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.freeze_selection import admit_freeze_selection
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.optimizer.optimizer_failure import optimizer_failure
from kamerton_mojo.runner.tensor_artifacts import _target, decode_tensor_view
from kamerton_mojo.runner.train.training_phase_identity import (
    _phase_content_identity,
)


def _admit_initial_device_continuity[
    SourceType: OptimizerParameterSource
](
    configuration: ConfigurationRecord,
    source: SourceType,
    initialization_sha256: String,
    initialization: AuthenticatedInitializationInput,
) raises OptimizerStateError -> _OptimizerDeviceContinuity:
    """Caller retains the existing actual initialization-record/predecessor join."""
    var generation = _authenticate_parameter_source(
        _plan(configuration.model_configuration()), source
    )
    return _initial_device_continuity(
        configuration,
        initialization_sha256,
        initialization.parameter_seed(),
        generation,
    )


def _admit_device_reset_authority(
    var configuration: ConfigurationRecord,
    current: _OptimizerDeviceContinuity,
    source_update_count: UInt64,
    request: OptimizerResetRequest,
    result: OptimizerResetMaterialResult,
) raises OptimizerStateError -> _OptimizerDeviceResetAuthority:
    """Existing typed reset admission; no new invocation or evidence shape."""
    return _OptimizerDeviceResetAuthority(
        configuration^, current, source_update_count, request, result
    )


@fieldwise_init
struct PreparedUpdateStepInputs(Movable):
    """Pre-decoded Float32 operands, operand digest, and authenticated identities."""

    var input_identity: List[UInt8]
    var target_identity: List[UInt8]
    var operand_sha256: String
    var target_bits: List[UInt32]
    var input_f32: List[Float32]
    var target_f32: List[Float32]


def _u32_words(storage_bits: List[UInt64]) -> List[UInt32]:
    var words = List[UInt32](capacity=len(storage_bits))
    for bits in storage_bits:
        words.append(UInt32(bits))
    return words^


def u32_to_f32_words(words: List[UInt32]) -> List[Float32]:
    var floats = List[Float32](capacity=len(words))
    for word in words:
        floats.append(bitcast[DType.float32](word))
    return floats^


def prepare_update_step_inputs(
    configuration: ConfigurationRecord,
    *,
    input_payload: RunnerInputPayload,
    target_payload: RunnerInputPayload,
) raises OperationFailure -> PreparedUpdateStepInputs:
    """Decode, convert, and digest one input/target TensorPack pair once before READY."""
    var model = configuration.model_configuration()
    var workload: WorkloadConfiguration
    try:
        workload = configuration.workload_configuration()
    except _:
        raise _usage("device_training_workload_absent")
    var input_view = decode_tensor_view(
        input_payload,
        "input",
        [UInt64(workload.batch_size()), UInt64(model.input_width())],
        "fp32",
    )
    var target_view = _target(configuration, target_payload)
    var input_bits = _u32_words(input_view.storage_bits())
    var input_f32 = u32_to_f32_words(input_bits)
    var target_bits = _u32_words(target_view.storage_bits())
    var target_f32 = u32_to_f32_words(target_bits)
    var operand_sha: String
    try:
        operand_sha = hash_update_step_operands(
            input_bits=input_bits, target_bits=target_bits
        )
    except error:
        raise optimizer_failure(error)
    var input_identity = _phase_content_identity(
        input_payload.reference(), "input"
    )
    var target_identity = _phase_content_identity(
        target_payload.reference(), "target"
    )
    return PreparedUpdateStepInputs(
        input_identity=input_identity^,
        target_identity=target_identity^,
        operand_sha256=operand_sha,
        target_bits=target_bits^,
        input_f32=input_f32^,
        target_f32=target_f32^,
    )


def hash_configuration_record(
    configuration: ConfigurationRecord,
) raises OperationFailure -> String:
    """Serialize and hash one validated ConfigurationRecord once before READY."""
    var bytes: List[UInt8]
    try:
        bytes = serialize_configuration(configuration)
    except _:
        raise _usage("invalid_configuration_record")
    try:
        return _sha256_hex(bytes)
    except _:
        raise _usage("invalid_configuration_record")


def admit_prepared_device_update_authority(
    *,
    configuration: ConfigurationRecord,
    configuration_sha256: String,
    source_generation: String,
    source_update_count: UInt64,
    initialization_sha256: String,
    initialization: AuthenticatedInitializationInput,
    prepared: PreparedUpdateStepInputs,
    freeze_selection: OptimizerFreezeSelection,
    freeze_identity: List[UInt8],
) raises OperationFailure -> _OptimizerDeviceUpdateAuthority:
    """Single authority constructor shared by train-step, selftest, and multi-step train."""
    try:
        return _OptimizerDeviceUpdateAuthority(
            configuration=configuration.copy(),
            configuration_sha256=configuration_sha256,
            source_generation=source_generation,
            source_update_count=source_update_count,
            initialization_sha256=initialization_sha256,
            parameter_seed=initialization.parameter_seed(),
            input_identity=prepared.input_identity.copy(),
            target_identity=prepared.target_identity.copy(),
            freeze_identity=freeze_identity.copy(),
            operand_sha256=prepared.operand_sha256,
            target_bits=prepared.target_bits.copy(),
            input_f32=prepared.input_f32.copy(),
            target_f32=prepared.target_f32.copy(),
            freeze_selection=freeze_selection.copy(),
        )
    except error:
        raise optimizer_failure(error)


def _admit_device_update_authority(
    var configuration: ConfigurationRecord,
    source_generation: String,
    source_update_count: UInt64,
    initialization_sha256: String,
    initialization_input: AuthenticatedInitializationInput,
    input_payload: RunnerInputPayload,
    target_payload: RunnerInputPayload,
    freeze_payload: RunnerInputPayload,
) raises OperationFailure -> _OptimizerDeviceUpdateAuthority:
    """Compose authenticated input/target/freeze admission for one update phase."""
    var prepared = prepare_update_step_inputs(
        configuration,
        input_payload=input_payload,
        target_payload=target_payload,
    )
    var freeze = admit_freeze_selection(
        freeze_payload, configuration.model_configuration()
    )
    var freeze_identity = _phase_content_identity(
        freeze_payload.reference(), "freeze_selection"
    )
    var configuration_sha = hash_configuration_record(configuration)
    return admit_prepared_device_update_authority(
        configuration=configuration,
        configuration_sha256=configuration_sha,
        source_generation=source_generation,
        source_update_count=source_update_count,
        initialization_sha256=initialization_sha256,
        initialization=initialization_input,
        prepared=prepared,
        freeze_selection=freeze,
        freeze_identity=freeze_identity,
    )
