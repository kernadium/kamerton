"""Device-generic optimizer checkpoint loading and terminal publication."""

from std.collections import List

from kamerton_mojo.configuration import (
    ConfigurationError,
    ConfigurationRecord,
    ExecutionConfiguration,
    OptimizerConfiguration,
)
from kamerton_mojo.configuration.model_identity import _model_identity
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerBuffers,
    ModelOptimizerOps,
    ModelParameterOptimizerBuffers,
)
from kamerton_mojo.engine.device_backend import ComputeBackend
from kamerton_mojo.engine.initialization import InitializedEngine
from kamerton_mojo.engine.model_engine import ModelEngine
from kamerton_mojo.engine.model_parameters import (
    build_parameter_fingerprint_template,
)
from kamerton_mojo.engine.state import (
    EngineStateDump,
    dump_state as dump_parameters,
)
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceContinuity,
)
from kamerton_mojo.optimizer.device.device_snapshot_port import (
    _OptimizerDeviceMomentSnapshot,
    _OptimizerDeviceSnapshotReceipt,
    _OptimizerDeviceSnapshotRequest,
    _adopt_device_snapshot,
    _device_snapshot_request,
)
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.persistence_types import (
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
)
from kamerton_mojo.optimizer.q8.q8_codebooks import _q8_codebook_upload_request
from kamerton_mojo.optimizer.reset.reset_event_types import OptimizerResetEvent
from kamerton_mojo.optimizer.resident.resident_state_ports import (
    _OptimizerResidentState,
    _ResidentInitializationCandidate,
    _resident_initialization,
)
from kamerton_mojo.optimizer.state import (
    OptimizerMomentKind,
    OptimizerMomentStorageKind,
    OptimizerState,
)
from kamerton_mojo.optimizer.state_support.state_dump import (
    _encode_neuron_reset_ledger,
    dump_state as dump_optimizer,
    validate_state,
)
from kamerton_mojo.optimizer.state_support.state_factory import create_state
from kamerton_mojo.optimizer.state_support.state_payload_identity import _hash
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from kamerton_mojo.runner.reset.reset_event_admission import (
    require_reset_lineage,
)


@fieldwise_init
struct _AdmittedCheckpointConfig(Movable):
    var bytes: List[UInt8]
    var execution: ExecutionConfiguration


@fieldwise_init
struct ModelCheckpointPublication(Movable):
    """Published terminal parameter and optimizer checkpoint payloads."""

    var parameters: EngineStateDump
    var optimizer: OptimizerStateArtifactPayloads
    var continuity: _OptimizerDeviceContinuity
    var update_count: UInt64

    def into_optimizer(deinit self) -> OptimizerStateArtifactPayloads:
        return self.optimizer^


@fieldwise_init
struct LoadedModelOptimizerState[Ops: ModelOptimizerOps](Movable):
    """Authenticated resident optimizer state, device buffers, and fingerprint."""

    var resident_state: Optional[_OptimizerResidentState]
    var buffers: Optional[
        ModelOptimizerBuffers[Self.Ops.Backend.F32, Self.Ops.U8, Self.Ops.U64]
    ]
    var fingerprint_template: Optional[Self.Ops.U8]
    var fingerprint_offsets: List[Int]
    var update_count: UInt64


def _admit_model_checkpoint_config[
    Backend: ComputeBackend
](
    engine: ModelEngine[Backend], configuration: ConfigurationRecord
) raises -> _AdmittedCheckpointConfig:
    var config_bytes: List[UInt8]
    var execution: ExecutionConfiguration
    try:
        config_bytes = serialize_configuration(configuration)
        execution = configuration.execution_configuration()
        _ = configuration.optimizer_configuration()
        if (
            execution.compute_data_type().identifier()
            != engine.storage_dtype_identifier()
        ):
            raise ConfigurationError.semantic
        if _model_identity(configuration._model) != _model_identity(
            engine.model_configuration()
        ):
            raise ConfigurationError.semantic
        if configuration.has_workload_configuration():
            var workload = configuration.workload_configuration()
            var eng_wl = engine.workload_configuration()
            if (
                workload.batch_size() != eng_wl.batch_size()
                or workload.loss_identity().identifier()
                != eng_wl.loss_identity().identifier()
            ):
                raise ConfigurationError.semantic
    except _:
        raise Error("model_checkpoint:configuration_refused")
    return _AdmittedCheckpointConfig(config_bytes^, execution^)


def _require_model_checkpoint_join[
    Backend: ComputeBackend
](
    engine: ModelEngine[Backend],
    source: _EngineParameterSource,
    configuration: ConfigurationRecord,
    candidate: OptimizerStateAndLedger,
    continuity: _OptimizerDeviceContinuity,
) raises -> _AdmittedCheckpointConfig:
    var admitted = _admit_model_checkpoint_config(engine, configuration)
    var ledger_sha: String
    var model = configuration._model
    var optimizer = configuration._optimizer.value()
    try:
        var config_sha = _hash(admitted.bytes)
        _ = validate_state(
            optimizer,
            model,
            admitted.execution,
            config_sha,
            source,
            candidate,
        )
        ledger_sha = _hash(
            _encode_neuron_reset_ledger(
                model, candidate._neuron_reset_generation_ledger
            )
        )
        var join_ok = (
            candidate.parameter_generation_id()
            == engine.parameter_generation_id()
            and source._engine.parameter_fingerprint_sha256()
            == engine.parameter_fingerprint_sha256()
            and continuity.configuration_sha256 == config_sha
            and continuity.generation == candidate.parameter_generation_id()
            and continuity.parameter_seed == engine.parameter_seed()
            and continuity.initialization_sha256
            == candidate.initialization_event_identity_sha256()
            and _hash(_encode_neuron_reset_ledger(model, continuity.ledger))
            == ledger_sha
        )
        if not join_ok or (
            candidate.ledger_entry_count() != 0
            and not continuity.last_reset_evidence
        ):
            raise OptimizerStateError.invalid_reset_authority
    except _:
        raise Error("model_checkpoint:join_refused")
    if continuity.last_reset_evidence:
        var event: OptimizerResetEvent
        try:
            event = (
                continuity.last_reset_evidence.value().reset_artifacts().event()
            )
        except _:
            raise Error("model_checkpoint:reset_event_refused")
        try:
            require_reset_lineage(
                engine.model_configuration(),
                candidate,
                engine.parameter_seed(),
                continuity.initialization_sha256,
                ledger_sha,
                event,
            )
        except _:
            raise Error("model_checkpoint:reset_lineage_refused")
    return admitted^


def _upload_param_moments[
    Ops: ModelOptimizerOps
](
    mut ops: Ops,
    mut backend: Ops.Backend,
    candidate: OptimizerStateAndLedger,
    index: UInt64,
) raises -> ModelParameterOptimizerBuffers[Ops.Backend.F32, Ops.U8]:
    var name: String
    var is_fp32: Bool
    var first_words: List[UInt32]
    var second_words: List[UInt32]
    var first_codes = List[UInt8]()
    var second_codes = List[UInt8]()
    var first = OptimizerMomentKind.first
    var second = OptimizerMomentKind.second
    try:
        name = candidate.parameter_name_at(index)
        is_fp32 = (
            candidate.moment_storage_kind_at(index, first)
            == OptimizerMomentStorageKind.fp32
        )
        if is_fp32:
            first_words = candidate.moment_fp32_bits_at(index, first)
            second_words = candidate.moment_fp32_bits_at(index, second)
        else:
            ref opt = candidate._optimizer_state
            first_words = opt.moment_q8_scale_bits_at(index, first)
            second_words = opt.moment_q8_scale_bits_at(index, second)
            first_codes = opt.moment_q8_codes_at(index, first)
            second_codes = opt.moment_q8_codes_at(index, second)
    except error:
        raise Error("model_checkpoint:" + error.identifier())
    if is_fp32:
        return ModelParameterOptimizerBuffers[Ops.Backend.F32, Ops.U8](
            name,
            ops.upload_f32_words(backend, first_words),
            ops.upload_f32_words(backend, second_words),
        )
    return ModelParameterOptimizerBuffers[Ops.Backend.F32, Ops.U8](
        name,
        ops.upload_u8(backend, first_codes),
        ops.upload_f32_words(backend, first_words),
        ops.upload_u8(backend, second_codes),
        ops.upload_f32_words(backend, second_words),
    )


@fieldwise_init
struct _TerminalPublicationAdmission(Movable):
    var optimizer: OptimizerConfiguration
    var continuity: _OptimizerDeviceContinuity

    def into_continuity(deinit self) -> _OptimizerDeviceContinuity:
        return self.continuity^


def _upload_optimizer_buffers[
    Ops: ModelOptimizerOps
](
    mut ops: Ops,
    mut backend: Ops.Backend,
    candidate: OptimizerStateAndLedger,
    logical: _ResidentInitializationCandidate,
) raises -> ModelOptimizerBuffers[Ops.Backend.F32, Ops.U8, Ops.U64]:
    var first_products = List[UInt32]()
    var second_products = List[UInt32]()
    try:
        for ordinal in range(Int(candidate.cohort_count())):
            first_products.append(
                candidate.cohort_product_bits_at(
                    OptimizerMomentKind.first, UInt64(ordinal)
                )
            )
            second_products.append(
                candidate.cohort_product_bits_at(
                    OptimizerMomentKind.second, UInt64(ordinal)
                )
            )
    except _:
        raise Error("model_checkpoint:state_read_refused")
    var states = List[ModelParameterOptimizerBuffers[Ops.Backend.F32, Ops.U8]]()
    var needs_q8 = False
    for idx in range(Int(candidate.parameter_state_count())):
        var state = _upload_param_moments(ops, backend, candidate, UInt64(idx))
        needs_q8 = needs_q8 or state.uses_blockwise_q8()
        states.append(state^)
    var signed_cb = List[Ops.U8]()
    var unsigned_cb = List[Ops.U8]()
    if needs_q8:
        var cb_req = _q8_codebook_upload_request()
        signed_cb.append(ops.upload_u8(backend, cb_req.signed))
        unsigned_cb.append(ops.upload_u8(backend, cb_req.unsigned))
    var count_vals = List[UInt64](capacity=1)
    count_vals.append(candidate.update_count())
    return ModelOptimizerBuffers[Ops.Backend.F32, Ops.U8, Ops.U64](
        states^,
        ops.upload_f32_words(backend, first_products),
        ops.upload_f32_words(backend, second_products),
        ops.upload_u64(backend, count_vals),
        signed_cb^,
        unsigned_cb^,
        ops.upload_u8(backend, logical.request.gradient_template),
        logical.request.gradient_payload_offsets.copy(),
        logical.request.gradient_crc_offsets.copy(),
    )


def load_model_optimizer_checkpoint[
    Ops: ModelOptimizerOps
](
    mut engine: ModelEngine[Ops.Backend],
    mut ops: Ops,
    source: _EngineParameterSource,
    configuration: ConfigurationRecord,
    candidate: OptimizerStateAndLedger,
    continuity: _OptimizerDeviceContinuity,
) raises -> LoadedModelOptimizerState[Ops]:
    """Authenticate checkpoint join and upload moments into one buffer owner."""
    if not engine.has_parameter_seed() or engine.has_forward_cache():
        raise Error("model_checkpoint:initial_state_refused")
    _ = _require_model_checkpoint_join(
        engine, source, configuration, candidate, continuity
    )
    var fp_spec = build_parameter_fingerprint_template(
        engine.model_configuration()
    )
    var fp_template = ops.upload_u8(engine._backend, fp_spec.bytes)
    if (
        ops.compute_parameter_fingerprint(
            engine._backend, engine._masters, fp_template, fp_spec.offsets
        )
        != engine.parameter_fingerprint_sha256()
    ):
        raise Error("model_checkpoint:parameter_fingerprint_mismatch")
    var retained: _OptimizerDeviceContinuity
    try:
        retained = continuity.copy()
        retained.checkpoint_source_configuration_sha256 = (
            candidate._source_configuration_sha256
        )
        retained.checkpoint_source_compatibility = (
            candidate._source_compatibility
        )
    except _:
        raise Error("model_checkpoint:continuity_copy_refused")
    var logical: _ResidentInitializationCandidate
    try:
        logical = _resident_initialization(
            engine.model_configuration(),
            configuration._optimizer.value(),
            candidate.parameter_generation_id(),
        )
    except error:
        raise Error("model_checkpoint:" + error.identifier())
    var buffers = _upload_optimizer_buffers(
        ops, engine._backend, candidate, logical
    )
    logical.state.continuity = Optional(retained^)
    return LoadedModelOptimizerState[Ops](
        Optional(logical^.take_state()),
        Optional(buffers^),
        Optional(fp_template^),
        fp_spec.offsets.copy(),
        candidate.update_count(),
    )


def _download_optimizer_snapshot[
    Ops: ModelOptimizerOps
](
    mut ops: Ops,
    mut backend: Ops.Backend,
    mut buffers: ModelOptimizerBuffers[Ops.Backend.F32, Ops.U8, Ops.U64],
    request: _OptimizerDeviceSnapshotRequest,
) raises -> _OptimizerDeviceSnapshotReceipt:
    if len(buffers.parameter_states) != len(request.parameters):
        raise Error("model_checkpoint:moment_inventory_refused")
    var moments = List[_OptimizerDeviceMomentSnapshot](
        capacity=len(request.parameters)
    )
    for idx in range(len(request.parameters)):
        ref state = buffers.parameter_states[idx]
        ref expected = request.parameters[idx]
        if (
            state.canonical_name != expected.canonical_name
            or state.uses_blockwise_q8() == expected.fp32
        ):
            raise Error("model_checkpoint:moment_storage_refused")
        if expected.fp32:
            moments.append(
                _OptimizerDeviceMomentSnapshot(
                    ops.download_f32_words(backend, state.fp32_first[0]),
                    ops.download_f32_words(backend, state.fp32_second[0]),
                    List[UInt8](),
                    List[UInt8](),
                    List[UInt32](),
                    List[UInt32](),
                )
            )
        else:
            moments.append(
                _OptimizerDeviceMomentSnapshot(
                    List[UInt32](),
                    List[UInt32](),
                    ops.download_u8(backend, state.q8_first_codes[0]),
                    ops.download_u8(backend, state.q8_second_codes[0]),
                    ops.download_f32_words(backend, state.q8_first_scales[0]),
                    ops.download_f32_words(backend, state.q8_second_scales[0]),
                )
            )
    var counts = ops.download_u64(backend, buffers.update_count)
    if len(counts) != 1:
        raise Error("model_checkpoint:update_count_refused")
    return _OptimizerDeviceSnapshotReceipt(
        moments^,
        ops.download_f32_words(backend, buffers.first_beta_products),
        ops.download_f32_words(backend, buffers.second_beta_products),
        counts[0],
    )


def optimizer_configurations_match(
    lhs: OptimizerConfiguration, rhs: OptimizerConfiguration
) -> Bool:
    return (
        lhs.optimizer_variant().identifier()
        == rhs.optimizer_variant().identifier()
        and lhs.learning_rate() == rhs.learning_rate()
        and lhs.beta_one() == rhs.beta_one()
        and lhs.beta_two() == rhs.beta_two()
        and lhs.optimizer_epsilon() == rhs.optimizer_epsilon()
        and lhs.weight_decay() == rhs.weight_decay()
    )


def _admit_terminal_publication[
    Backend: ComputeBackend
](
    engine: ModelEngine[Backend],
    resident: _OptimizerResidentState,
    configuration: ConfigurationRecord,
) raises -> _TerminalPublicationAdmission:
    if (
        engine.has_forward_cache()
        or not configuration.has_optimizer_configuration()
    ):
        raise Error("model_checkpoint:terminal_state_refused")
    if (
        not resident.continuity
        or resident.generation != engine.parameter_generation_id()
    ):
        raise Error("model_checkpoint:continuity_missing")
    var optimizer = configuration._optimizer.value()
    if not optimizer_configurations_match(optimizer, resident.configuration):
        raise Error("model_checkpoint:optimizer_configuration_refused")
    var continuity: _OptimizerDeviceContinuity
    try:
        continuity = resident.continuity.value().copy()
    except _:
        raise Error("model_checkpoint:continuity_copy_refused")
    return _TerminalPublicationAdmission(optimizer, continuity^)


def publish_model_checkpoint[
    Ops: ModelOptimizerOps
](
    mut engine: ModelEngine[Ops.Backend],
    mut ops: Ops,
    resident: _OptimizerResidentState,
    mut buffers: ModelOptimizerBuffers[Ops.Backend.F32, Ops.U8, Ops.U64],
    mut fingerprint_template: Ops.U8,
    fingerprint_offsets: List[Int],
    configuration: ConfigurationRecord,
) raises -> ModelCheckpointPublication:
    """Download terminal parameters and moments once and emit canonical bytes."""
    var term = _admit_terminal_publication(engine, resident, configuration)
    var computed_fp = ops.compute_parameter_fingerprint(
        engine._backend,
        engine._masters,
        fingerprint_template,
        fingerprint_offsets,
    )
    if engine.has_parameter_fingerprint():
        if computed_fp != engine.parameter_fingerprint_sha256():
            raise Error("model_checkpoint:parameter_fingerprint_mismatch")
    else:
        engine.set_parameter_fingerprint_sha256(computed_fp)
    var captured: InitializedEngine
    try:
        captured = engine.capture_terminal_parameters()
    except error:
        raise Error(error.message())
    var source = _EngineParameterSource(captured^)
    var model = engine.model_configuration()
    var state: OptimizerState
    try:
        state = create_state(term.optimizer, model, source)
    except _:
        raise Error("model_checkpoint:state_plan_refused")
    var snap_req = _device_snapshot_request(state)
    _adopt_device_snapshot(
        state,
        snap_req,
        _download_optimizer_snapshot(ops, engine._backend, buffers, snap_req),
    )
    var candidate: OptimizerStateAndLedger
    try:
        candidate = OptimizerStateAndLedger(
            state^, term.continuity.ledger.copy()
        )
        candidate._source_configuration_sha256 = (
            term.continuity.checkpoint_source_configuration_sha256
        )
        candidate._source_compatibility = (
            term.continuity.checkpoint_source_compatibility
        )
    except _:
        raise Error("model_checkpoint:ledger_copy_refused")
    var admitted = _require_model_checkpoint_join(
        engine, source, configuration, candidate, term.continuity
    )
    var parameters: EngineStateDump
    try:
        parameters = dump_parameters(source._engine)
    except _:
        raise Error("model_checkpoint:parameter_dump_refused")
    var payloads: OptimizerStateArtifactPayloads
    try:
        payloads = dump_optimizer(
            term.optimizer,
            model,
            admitted.execution,
            _hash(admitted.bytes),
            source,
            candidate,
        )
    except _:
        raise Error("model_checkpoint:optimizer_dump_refused")
    return ModelCheckpointPublication(
        parameters^,
        payloads^,
        term^.into_continuity(),
        candidate.update_count(),
    )
