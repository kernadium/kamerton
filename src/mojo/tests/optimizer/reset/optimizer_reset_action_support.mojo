"""Atomic ModelTrainer reset execution, refusal, and evidence assertions."""

from std.collections import List
from std.testing import assert_equal

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    LossIdentity,
    ModelConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.configuration.validation import (
    _validate_configuration_records,
)
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.optimizer import (
    NeuronResetGenerationLedger,
    OptimizerMomentKind,
    OptimizerResetCoordinate,
    OptimizerResetRequest,
    OptimizerResetSelection,
    OptimizerStateAndLedger,
    load_state,
)
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceContinuity,
    _OptimizerDeviceResetAuthority,
)
from kamerton_mojo.optimizer.reset.reset_admission import (
    _advance_ledger,
    _intermediate_cohort_ordinal,
)
from kamerton_mojo.optimizer.reset.reset_event_encoding import _encode_event
from kamerton_mojo.optimizer.reset.reset_event_types import (
    OptimizerResetEvent,
    OptimizerResetEventSlice,
    OptimizerResetEvidence,
)
from kamerton_mojo.optimizer.reset.reset_identity import (
    _parameter_seed_identity,
)
from kamerton_mojo.optimizer.reset.reset_material_admission import (
    _material_request,
)
from kamerton_mojo.optimizer.reset.reset_material_types import (
    OptimizerResetMaterialResult,
)
from kamerton_mojo.optimizer.state_support.state_dump import (
    _encode_neuron_reset_ledger,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import _hash
from kamerton_mojo.runner.optimizer.cpu_optimizer_ops import CpuOptimizerOps
from kamerton_mojo.runner.optimizer.model_trainer import ModelTrainer
from kamerton_mojo.runner.optimizer.model_trainer_factory import (
    open_cpu_trainer,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_transaction import (
    _admit_device_reset_authority,
)
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.optimizer.reset.optimizer_reset_material_support import _Provider
from tests.optimizer.reset.optimizer_reset_state_support import (
    _ACTION_SHA256,
    _FAULT_NONE,
    _INITIALIZATION_SHA256,
    _reset_versions,
)
from tests.optimizer.state.optimizer_state_create_support import (
    _source_generation,
)


@fieldwise_init
struct _CpuResetOutcome(Movable):
    var source: _EngineParameterSource
    var state_and_ledger: OptimizerStateAndLedger
    var evidence: OptimizerResetEvidence


def _reset_configuration_record(
    model: ModelConfiguration, optimizer: OptimizerConfiguration
) raises -> ConfigurationRecord:
    var execution = _execution("fp32")
    try:
        var optional_opt: Optional[OptimizerConfiguration] = optimizer
        return _validate_configuration_records(
            "kamerton:configuration:1.0",
            model,
            Optional[WorkloadConfiguration](),
            optional_opt,
            execution^,
        )
    except error:
        raise Error("unexpected_reset_config_refusal:" + error.identifier())


def _reset_configuration_sha256(
    model: ModelConfiguration, optimizer: OptimizerConfiguration
) raises -> String:
    var cfg = _reset_configuration_record(model, optimizer)
    var bytes: List[UInt8]
    try:
        bytes = serialize_configuration(cfg)
    except error:
        raise Error("unexpected_reset_config_serialize:" + error.identifier())
    try:
        return _hash(bytes)
    except error:
        raise Error("unexpected_reset_config_hash:" + error.identifier())


def _decode_reset_outcome(
    mut trainer: ModelTrainer[CpuOptimizerOps[DType.float32]],
    authority: _OptimizerDeviceResetAuthority,
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    cfg_sha: String,
    var evidence: OptimizerResetEvidence,
) raises -> _CpuResetOutcome:
    var published = trainer.publish_checkpoint(authority.configuration)
    var captured: InitializedEngine
    try:
        captured = trainer.engine.capture_terminal_parameters()
    except error:
        raise Error(error.message())
    var after_source = _EngineParameterSource(captured^)
    var descriptor_bytes = published.optimizer.descriptor_bytes()
    var execution = _execution("fp32")
    var loaded: OptimizerStateAndLedger
    try:
        var descriptor_sha = _hash(descriptor_bytes)
        loaded = load_state(
            optimizer,
            model,
            execution,
            cfg_sha,
            after_source,
            published.optimizer,
            UInt64(len(descriptor_bytes)),
            descriptor_sha,
        )
    except error:
        raise Error(error.identifier())
    return _CpuResetOutcome(after_source^, loaded^, evidence^)


def _prior_reset_evidence(
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    current: OptimizerStateAndLedger,
    initialization_seed: UInt64,
) raises -> Optional[OptimizerResetEvidence]:
    if current.ledger_entry_count() == 0:
        return Optional[OptimizerResetEvidence]()
    var versions = _reset_versions()
    try:
        var ledger = current._neuron_reset_generation_ledger.copy()
        var ledger_payload = _encode_neuron_reset_ledger(model, ledger)
        var ledger_sha = _hash(ledger_payload)
        var slices = List[OptimizerResetEventSlice](
            capacity=Int(current.ledger_entry_count())
        )
        for index in range(Int(current.ledger_entry_count())):
            var entry = current.ledger_entry_at(UInt64(index))
            var coord = OptimizerResetCoordinate(
                entry.block_number(), entry.intermediate_index()
            )
            var cohort = _intermediate_cohort_ordinal(model, coord)
            slices.append(
                OptimizerResetEventSlice(
                    OptimizerResetSelection(
                        coord, cohort, entry.neuron_reset_generation()
                    ),
                    _ACTION_SHA256,
                    _ACTION_SHA256,
                    _ACTION_SHA256,
                )
            )
        var event = OptimizerResetEvent(
            _ACTION_SHA256,
            _INITIALIZATION_SHA256,
            _ACTION_SHA256,
            _parameter_seed_identity(initialization_seed),
            optimizer.optimizer_variant(),
            slices,
            current.parameter_generation_id(),
            current.parameter_generation_id(),
            ledger_sha,
            ledger_sha,
            versions,
        )
        var event_payload = _encode_event(event)
        var event_sha = _hash(event_payload)
        return Optional(
            OptimizerResetEvidence(
                ledger^,
                ledger_payload,
                ledger_sha,
                event^,
                event_payload,
                event_sha,
            )
        )
    except error:
        raise Error("unexpected_prior_reset_evidence:" + error.identifier())


def _execute_cpu_reset(
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    mut source: _EngineParameterSource,
    current: OptimizerStateAndLedger,
    request: OptimizerResetRequest,
    provider_fault: UInt8 = _FAULT_NONE,
    initialization_seed: UInt64 = 0,
) raises -> _CpuResetOutcome:
    var cfg = _reset_configuration_record(model, optimizer)
    var auth_cfg = _reset_configuration_record(model, optimizer)
    var cfg_sha = _reset_configuration_sha256(model, optimizer)
    var init_input = AuthenticatedInitializationInput(initialization_seed)
    var provider = _Provider(
        _model=model, _initialization_input=init_input, _fault=provider_fault
    )
    var capacity: WorkloadConfiguration
    try:
        capacity = WorkloadConfiguration(1, Optional[LossIdentity]())
    except _:
        raise Error("unexpected_reset_capacity")
    var prior_evidence = _prior_reset_evidence(
        model, optimizer, current, initialization_seed
    )
    var continuity: _OptimizerDeviceContinuity
    var material: OptimizerResetMaterialResult
    var authority: _OptimizerDeviceResetAuthority
    var evidence: OptimizerResetEvidence
    try:
        continuity = _OptimizerDeviceContinuity(
            cfg_sha,
            _INITIALIZATION_SHA256,
            initialization_seed,
            current.parameter_generation_id(),
            current._neuron_reset_generation_ledger.copy(),
            prior_evidence^,
        )
        var ledger = current.neuron_reset_generation_ledger()
        var advanced = _advance_ledger(model, ledger, request)
        var mat_req = _material_request(request, advanced.selections)
        material = provider.materialize_reset_material(mat_req)
        authority = _admit_device_reset_authority(
            auth_cfg^, continuity, current.update_count(), request, material
        )
        evidence = authority.evidence.copy()
    except error:
        raise Error(error.identifier())
    var prior_init = source._engine._initialization_input
    source._engine._initialization_input = Optional(init_input)
    var trainer: ModelTrainer[CpuOptimizerOps[DType.float32]]
    try:
        trainer = open_cpu_trainer[DType.float32](
            source, capacity, cfg, current, continuity
        )
    except error:
        source._engine._initialization_input = prior_init
        raise Error(error.message())
    source._engine._initialization_input = prior_init
    try:
        _ = trainer.apply_reset(authority, material)
    except error:
        raise Error(error.message())
    return _decode_reset_outcome(
        trainer, authority, model, optimizer, cfg_sha, evidence^
    )


def _refusal(
    model: ModelConfiguration,
    configuration: OptimizerConfiguration,
    mut source: _EngineParameterSource,
    current: OptimizerStateAndLedger,
    request: OptimizerResetRequest,
    provider_fault: UInt8,
    initialization_seed: UInt64 = 0,
) raises -> String:
    try:
        _ = _execute_cpu_reset(
            model,
            configuration,
            source,
            current,
            request,
            provider_fault,
            initialization_seed,
        )
    except error:
        return String(error)
    return "not_refused"


@fieldwise_init
struct _ResetCandidateReadings(Movable):
    var observed_generation: String
    var selected_first: UInt32
    var selected_second: UInt32
    var peer_first: UInt32
    var ledger_generation: UInt32
    var selected_moment: UInt32
    var peer_moment: UInt32
    var event_slice_count: UInt64
    var event_seed: String
    var up_first: UInt64
    var up_second: UInt64
    var gate_first: UInt64
    var gate_second: UInt64
    var down_first: UInt64
    var down_second: UInt64


def _read_reset_outcome(
    outcome: _CpuResetOutcome,
) raises -> _ResetCandidateReadings:
    var observed_generation = outcome.source._engine.parameter_generation_id()
    var selected_first: UInt32
    var selected_second: UInt32
    var peer_first: UInt32
    var ledger_generation: UInt32
    var selected_moment: UInt32
    var peer_moment: UInt32
    var event_slice_count: UInt64
    var event_seed: String
    try:
        ref step = outcome.state_and_ledger
        selected_first = step.cohort_product_bits_at(
            OptimizerMomentKind.first, 5
        )
        selected_second = step.cohort_product_bits_at(
            OptimizerMomentKind.second, 5
        )
        peer_first = step.cohort_product_bits_at(OptimizerMomentKind.first, 4)
        ledger_generation = step.ledger_entry_at(0).neuron_reset_generation()
        selected_moment = step.moment_fp32_bits_at(
            2, OptimizerMomentKind.first
        )[2]
        peer_moment = step.moment_fp32_bits_at(2, OptimizerMomentKind.first)[0]
        var event = outcome.evidence.reset_artifacts().event()
        event_slice_count = event.selected_slice_count()
        event_seed = event.parameter_seed()
    except error:
        raise Error(
            "unexpected_reset_outcome_read_refusal:" + error.identifier()
        )
    var up_bits: List[UInt64]
    var gate_bits: List[UInt64]
    var down_bits: List[UInt64]
    try:
        up_bits = outcome.source._engine.parameter_storage_bits_at(2)
        gate_bits = outcome.source._engine.parameter_storage_bits_at(3)
        down_bits = outcome.source._engine.parameter_storage_bits_at(4)
    except error:
        raise Error(
            "unexpected_reset_outcome_param_refusal:" + error.identifier()
        )
    return _ResetCandidateReadings(
        observed_generation=observed_generation,
        selected_first=selected_first,
        selected_second=selected_second,
        peer_first=peer_first,
        ledger_generation=ledger_generation,
        selected_moment=selected_moment,
        peer_moment=peer_moment,
        event_slice_count=event_slice_count,
        event_seed=event_seed,
        up_first=up_bits[2],
        up_second=up_bits[3],
        gate_first=gate_bits[2],
        gate_second=gate_bits[3],
        down_first=down_bits[1],
        down_second=down_bits[4],
    )


def _assert_reset_outcome_authorities(
    outcome: _CpuResetOutcome,
    observed: _ResetCandidateReadings,
) raises:
    ref step = outcome.state_and_ledger
    assert_equal(step.parameter_generation_id(), observed.observed_generation)
    assert_equal(step.update_count(), UInt64(73))
    assert_equal(observed.selected_first, UInt32(0x3F800000))
    assert_equal(observed.selected_second, UInt32(0x3F800000))
    assert_equal(observed.peer_first, UInt32(0x3F000000))
    assert_equal(step.ledger_entry_count(), UInt64(1))
    assert_equal(observed.ledger_generation, UInt32(2))
    assert_equal(observed.selected_moment, UInt32(0))
    assert_equal(observed.peer_moment, UInt32(0x3F000000))
    assert_equal(observed.event_slice_count, UInt64(1))
    assert_equal(observed.event_seed, "0x0000000000000000")


def _assert_reset_payload_and_parameters(
    outcome: _CpuResetOutcome,
    observed: _ResetCandidateReadings,
    source: _EngineParameterSource,
) raises:
    ref artifacts = outcome.evidence.reset_artifacts()
    var event_sha256: String
    var ledger_sha256: String
    var event_payload: List[UInt8]
    try:
        event_payload = artifacts.event_payload()
        event_sha256 = _hash(event_payload)
        ledger_sha256 = _hash(artifacts.generation_ledger_payload())
    except error:
        raise Error(
            "unexpected_reset_outcome_hash_refusal:" + error.identifier()
        )
    assert_equal(event_sha256, artifacts.event_sha256())
    assert_equal(ledger_sha256, artifacts.generation_ledger_sha256())
    assert_equal(
        artifacts.generation_ledger_sha256(),
        "7f17ae0e87c8f64b59aa546db0e7f6e7224583fcbb66703b744208a71be47483",
    )
    assert_equal(observed.up_first, UInt64(0xBE8054B2))
    assert_equal(observed.up_second, UInt64(0xBF2B1972))
    assert_equal(observed.gate_first, UInt64(0xBEF00FC7))
    assert_equal(observed.gate_second, UInt64(0x3E86BE70))
    assert_equal(observed.down_first, UInt64(0x3C9ABFCE))
    assert_equal(observed.down_second, UInt64(0x3EA24D49))
    assert_equal(
        _source_generation(source) == observed.observed_generation, False
    )
