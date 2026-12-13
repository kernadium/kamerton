"""Exact nonzero checkpoint transport fixtures and reload ownership."""

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.engine.state import load_state as load_parameters
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceContinuity,
)
from kamerton_mojo.optimizer.persistence_types import OptimizerStateAndLedger
from kamerton_mojo.optimizer.reset.reset_event_types import (
    OptimizerResetEvidence,
)
from kamerton_mojo.optimizer.state import OptimizerMomentStorageKind
from kamerton_mojo.optimizer.state_support.state_compatibility import (
    _derive_compatibility,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import _hash
from kamerton_mojo.optimizer.state_support.state_persistence import (
    load_state as load_optimizer,
)
from kamerton_mojo.runner.optimizer.model_checkpoint import (
    ModelCheckpointPublication,
)
from kamerton_mojo.runner.optimizer.model_trainer import ModelTrainer
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from tests.graph.graph_forward_support import _initialize, _model, _workload
from tests.max_gpu.full_graph.max_gpu_full_graph_support import _gpu_engine
from tests.max_gpu.reset.max_gpu_reset_authority_support import _reset_model
from tests.max_gpu.training.max_gpu_training_phase_support import (
    _phase_configuration,
    _phase_initialization_sha,
)
from tests.max_gpu.training.max_gpu_training_reference_support import (
    _hybrid_configuration,
)
from tests.optimizer.step.optimizer_step_support import (
    _configuration,
    _current,
)


@fieldwise_init
struct _CheckpointFixture(Movable):
    var model: ModelConfiguration
    var workload: WorkloadConfiguration
    var optimizer: OptimizerConfiguration
    var configuration: ConfigurationRecord
    var trainer: ModelTrainer[MaxGpuOptimizerOps[DType.float32]]
    var source: _EngineParameterSource
    var candidate: OptimizerStateAndLedger
    var initialization_sha: String
    var bytes: List[UInt8]
    var historical_sha: String
    var continuity: _OptimizerDeviceContinuity


@fieldwise_init
struct _CheckpointContinuation(Movable):
    var input: List[Float32]
    var target: List[Float32]
    var publication: ModelCheckpointPublication


@fieldwise_init
struct _ResumedCheckpoint(Movable):
    var trainer: ModelTrainer[MaxGpuOptimizerOps[DType.float32]]
    var source: _EngineParameterSource
    var candidate: OptimizerStateAndLedger


def _fill_fixture(mut candidate: OptimizerStateAndLedger):
    ref state = candidate._optimizer_state
    state._cohort_ages._update_count = 7
    for index in range(Int(state.cohort_count())):
        state._cohort_ages._first_beta_product_bits[index] = 0x3F000000
        state._cohort_ages._second_beta_product_bits[index] = 0x3F400000
    for index in range(Int(state.parameter_state_count())):
        ref parameter = state._parameter_states[index]
        if (
            parameter._first_moment.storage_kind()
            == OptimizerMomentStorageKind.fp32
        ):
            for element in range(len(parameter._first_moment._fp32_bits)):
                parameter._first_moment._fp32_bits[element] = 0x3E000000
                parameter._second_moment._fp32_bits[element] = 0x3E800000
        else:
            for element in range(len(parameter._first_moment._q8_codes)):
                parameter._first_moment._q8_codes[element] = 255
                parameter._second_moment._q8_codes[element] = 255
            for block in range(len(parameter._first_moment._q8_scale_bits)):
                parameter._first_moment._q8_scale_bits[block] = 0x3F800000
                parameter._second_moment._q8_scale_bits[block] = 0x3E800000


def _checkpoint_fixture[hybrid: Bool]() raises -> _CheckpointFixture:
    var model = _reset_model() if hybrid else _model(output_width=3)
    var workload = _workload(2)
    var optimizer = _hybrid_configuration() if hybrid else _configuration()
    var configuration = _phase_configuration(model, workload, optimizer, "fp32")
    var historical_configuration = _phase_configuration(
        model, workload, optimizer, "bf16"
    )
    var initialized = _initialize(model, UInt64(0x123))
    var engine = _gpu_engine[DType.float32](initialized, workload)
    var source = _EngineParameterSource(initialized^)
    var candidate = _current(model, source, optimizer)
    _fill_fixture(candidate)
    var initialization_sha = _phase_initialization_sha(model, UInt64(0x123))
    candidate._neuron_reset_generation_ledger._initialization_event_identity_sha256 = (
        initialization_sha
    )
    var bytes: List[UInt8]
    var historical_bytes: List[UInt8]
    try:
        bytes = serialize_configuration(configuration)
        historical_bytes = serialize_configuration(historical_configuration)
    except _:
        raise Error("checkpoint_configuration_refused")
    var continuity: _OptimizerDeviceContinuity
    var historical_sha: String
    try:
        # A compatible historical source identity must survive current-config execution.
        historical_sha = _hash(historical_bytes)
        candidate._source_configuration_sha256 = historical_sha
        candidate._source_compatibility = Optional(
            _derive_compatibility(model, optimizer, configuration._execution)
        )
        continuity = _OptimizerDeviceContinuity(
            _hash(bytes),
            initialization_sha,
            UInt64(0x123),
            candidate.parameter_generation_id(),
            candidate._neuron_reset_generation_ledger.copy(),
            Optional[OptimizerResetEvidence](),
        )
    except _:
        raise Error("checkpoint_fixture_refused")
    var trainer = ModelTrainer[MaxGpuOptimizerOps[DType.float32]](
        engine^,
        MaxGpuOptimizerOps[DType.float32](),
        source,
        configuration,
        candidate,
        continuity,
    )
    return _CheckpointFixture(
        model=model^,
        workload=workload^,
        optimizer=optimizer^,
        configuration=configuration^,
        trainer=trainer^,
        source=source^,
        candidate=candidate^,
        initialization_sha=initialization_sha^,
        bytes=bytes^,
        historical_sha=historical_sha^,
        continuity=continuity^,
    )


def _reload_checkpoint(
    fixture: _CheckpointFixture,
    continuation: _CheckpointContinuation,
) raises -> _ResumedCheckpoint:
    var reloaded = _initialize(fixture.model, UInt64(0x123))
    try:
        load_parameters(
            reloaded,
            continuation.publication.parameters.bytes(),
            continuation.publication.parameters.artifact(),
        )
    except _:
        raise Error("checkpoint_parameter_reload_refused")
    var resumed_engine = _gpu_engine[DType.float32](reloaded, fixture.workload)
    var resumed_source = _EngineParameterSource(reloaded^)
    var resumed_candidate: OptimizerStateAndLedger
    try:
        var descriptor = continuation.publication.optimizer.descriptor_bytes()
        resumed_candidate = load_optimizer(
            fixture.optimizer,
            fixture.model,
            fixture.configuration._execution,
            _hash(fixture.bytes),
            resumed_source,
            continuation.publication.optimizer,
            UInt64(len(descriptor)),
            _hash(descriptor),
        )
    except _:
        raise Error("checkpoint_optimizer_reload_refused")
    var trainer = ModelTrainer[MaxGpuOptimizerOps[DType.float32]](
        resumed_engine^,
        MaxGpuOptimizerOps[DType.float32](),
        resumed_source,
        fixture.configuration,
        resumed_candidate,
        continuation.publication.continuity,
    )
    return _ResumedCheckpoint(trainer^, resumed_source^, resumed_candidate^)
