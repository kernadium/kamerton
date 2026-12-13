"""Production-reset fixtures and replay ports for diagnostic validation tests."""

from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from std.collections import (
    List,
)
from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    GraphParameterRole,
    ModelConfiguration,
    OptimizerConfiguration,
    ParameterShapePlan,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.validation import (
    _validate_configuration_records,
)
from kamerton_mojo.diagnostics import (
    COMPLETED_RESET_SNAPSHOT_SCHEMA,
    CompletedResetBinary32Payload,
    CompletedResetEventSnapshot,
    CompletedResetMaterialReplay,
    CompletedResetMaterialReplayRequest,
    CompletedResetMaterialSlice,
    CompletedResetMomentSnapshot,
    CompletedResetQ8Replay,
    CompletedResetQ8ReplayRequest,
    CompletedResetStateSnapshot,
    CompletedResetValidationError,
    CompletedResetValidationRule,
    DiagnosticNeuronCoordinate,
    DiagnosticResetPlan,
    ReadOnlyCompletedResetSnapshotSource,
)
from kamerton_mojo.optimizer import (
    OptimizerResetAuthorityValues,
    OptimizerResetCoordinate,
    OptimizerResetRequest,
    OptimizerResetSelection,
    OptimizerStateAndLedger,
)
from kamerton_mojo.optimizer.state_support.state_dump import (
    _encode_ledger,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import (
    _hash,
)
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
    _source,
    _source_generation,
)
from tests.dtype_conversion.dtype_conversion_support import (
    _execution,
)
from tests.optimizer.reset.optimizer_reset_action_support import (
    _CpuResetOutcome,
    _execute_cpu_reset,
    _reset_configuration_record,
    _reset_configuration_sha256,
)
from tests.optimizer.reset.optimizer_reset_state_support import (
    _current,
    _PRNG_SEMANTICS_ID,
    _reset_versions,
    _small_model,
)
from tests.optimizer.reset.optimizer_reset_material_support import (
    _material_values,
)
from tests.diagnostic.diagnostic_reset_parameter_support import (
    _binary_payload,
    _before_parameters,
    _after_parameters,
)
from tests.diagnostic.diagnostic_reset_receipt_support import (
    _cohort_payloads_before,
    _cohort_payloads_after,
    _before_ledger,
    _after_ledger,
    _after_event,
)


comptime _INITIALIZATION_SHA256 = (
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
)
comptime _ACTION_SHA256 = (
    "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
)
comptime _POLICY_SHA256 = (
    "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
)
comptime _INSPECTION_SHA256 = (
    "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
)


def _validation_configuration(
    model: ModelConfiguration, optimizer: OptimizerConfiguration
) raises -> ConfigurationRecord:
    var execution = _execution("fp32")
    try:
        var optional_optimizer: Optional[OptimizerConfiguration] = optimizer
        return _validate_configuration_records(
            "kamerton:configuration:1.0",
            model,
            Optional[WorkloadConfiguration](),
            optional_optimizer,
            execution^,
        )
    except error:
        raise Error(
            "unexpected_completed_configuration_refusal:" + error.identifier()
        )


struct _SnapshotSource(ReadOnlyCompletedResetSnapshotSource):
    var _snapshot: CompletedResetStateSnapshot

    def __init__(out self, var snapshot: CompletedResetStateSnapshot):
        self._snapshot = snapshot^

    def capture_authenticated(
        self,
    ) raises CompletedResetValidationError -> CompletedResetStateSnapshot:
        return self._snapshot.copy()


@fieldwise_init
struct _MaterialReplay(CompletedResetMaterialReplay):
    var _model: ModelConfiguration
    var _configuration_sha256: String
    var _fault: Bool

    def replay_completed_reset_material(
        self, request: CompletedResetMaterialReplayRequest
    ) raises CompletedResetValidationError -> List[CompletedResetMaterialSlice]:
        if (
            request.configuration_sha256() != self._configuration_sha256
            or request.parameter_seed() != "0x0000000000000000"
            or request.initialization_identity_sha256()
            != _INITIALIZATION_SHA256
        ):
            raise CompletedResetValidationError(
                _rule=CompletedResetValidationRule.material_replay
            )
        var result = List[CompletedResetMaterialSlice](
            capacity=Int(request.selected_slice_count())
        )
        for index in range(Int(request.selected_slice_count())):
            var slice = request.selected_slice_at(UInt64(index))
            var selection = OptimizerResetSelection(
                _coordinate=OptimizerResetCoordinate(
                    _block_number=UInt64(slice.block_number()),
                    _intermediate_index=UInt64(slice.intermediate_index()),
                ),
                _update_cohort_ordinal=slice.update_cohort_ordinal(),
                _neuron_reset_generation=slice.reset_generation(),
            )
            var up: List[UInt32]
            var gate: List[UInt32]
            var down: List[UInt32]
            try:
                up = _material_values(
                    self._model,
                    AuthenticatedInitializationInput(0),
                    GraphParameterRole.block_up_projection_weight,
                    selection,
                )
                gate = _material_values(
                    self._model,
                    AuthenticatedInitializationInput(0),
                    GraphParameterRole.block_gate_projection_weight,
                    selection,
                )
                down = _material_values(
                    self._model,
                    AuthenticatedInitializationInput(0),
                    GraphParameterRole.block_down_projection_weight,
                    selection,
                )
            except _:
                raise CompletedResetValidationError(
                    _rule=CompletedResetValidationRule.material_replay
                )
            if self._fault:
                up[0] = up[0] ^ UInt32(1)
            var up_payload: CompletedResetBinary32Payload
            var gate_payload: CompletedResetBinary32Payload
            var down_payload: CompletedResetBinary32Payload
            try:
                up_payload = _binary_payload(up)
                gate_payload = _binary_payload(gate)
                down_payload = _binary_payload(down)
            except _:
                raise CompletedResetValidationError(
                    _rule=CompletedResetValidationRule.material_replay
                )
            result.append(
                CompletedResetMaterialSlice(
                    slice,
                    up_payload^,
                    gate_payload^,
                    down_payload^,
                )
            )
        return result^


struct _NoQ8Replay(CompletedResetQ8Replay):
    var _available: Bool

    def __init__(out self):
        self._available = False

    def replay_completed_reset_q8(
        self, request: CompletedResetQ8ReplayRequest
    ) raises CompletedResetValidationError -> CompletedResetMomentSnapshot:
        _ = request.parameter_name()
        _ = self._available
        raise CompletedResetValidationError(
            _rule=CompletedResetValidationRule.q8_moment_replay
        )


struct _CompletedResetFixture(Movable):
    var configuration: ConfigurationRecord
    var configuration_sha256: String
    var initialization_input: AuthenticatedInitializationInput
    var model: ModelConfiguration
    var plan: DiagnosticResetPlan
    var before: CompletedResetStateSnapshot
    var after: CompletedResetStateSnapshot

    def __init__(
        out self,
        var configuration: ConfigurationRecord,
        configuration_sha256: String,
        initialization_input: AuthenticatedInitializationInput,
        model: ModelConfiguration,
        var plan: DiagnosticResetPlan,
        var before: CompletedResetStateSnapshot,
        var after: CompletedResetStateSnapshot,
    ):
        self.configuration = configuration^
        self.configuration_sha256 = configuration_sha256
        self.initialization_input = initialization_input
        self.model = model
        self.plan = plan^
        self.before = before^
        self.after = after^


def _before_state_snapshot(
    model: ModelConfiguration,
    parameter_plan: ParameterShapePlan,
    source: _EngineParameterSource,
    current: OptimizerStateAndLedger,
    optimizer: OptimizerConfiguration,
    configuration_sha256: String,
) raises -> CompletedResetStateSnapshot:
    var before_parameters = _before_parameters(parameter_plan, source, current)
    var before_cohorts = _cohort_payloads_before(current)
    var before_ledger = _before_ledger(model, current)
    var no_event = Optional[CompletedResetEventSnapshot]()
    var before = CompletedResetStateSnapshot(
        COMPLETED_RESET_SNAPSHOT_SCHEMA,
        configuration_sha256,
        _source_generation(source),
        optimizer.optimizer_variant().identifier(),
        before_parameters^,
        before_cohorts^,
        before_ledger^,
        no_event^,
    )
    return before^


def _after_state_snapshot(
    parameter_plan: ParameterShapePlan,
    outcome: _CpuResetOutcome,
    fault: UInt8,
    optimizer: OptimizerConfiguration,
    configuration_sha256: String,
) raises -> CompletedResetStateSnapshot:
    var after_parameters = _after_parameters(parameter_plan, outcome, fault)
    var after_cohorts = _cohort_payloads_after(outcome, fault)
    var after_ledger = _after_ledger(outcome)
    var event = _after_event(outcome, fault)
    var optional_event = Optional[CompletedResetEventSnapshot](event^)
    if fault == 6:
        optional_event = Optional[CompletedResetEventSnapshot]()
    var next_generation = outcome.source._engine.parameter_generation_id()
    var after = CompletedResetStateSnapshot(
        COMPLETED_RESET_SNAPSHOT_SCHEMA,
        configuration_sha256,
        next_generation,
        optimizer.optimizer_variant().identifier(),
        after_parameters^,
        after_cohorts^,
        after_ledger^,
        optional_event^,
    )
    return after^


def _completed_reset_request(
    model: ModelConfiguration,
    source: _EngineParameterSource,
    current: OptimizerStateAndLedger,
    configuration_sha256: String,
) raises -> OptimizerResetRequest:
    var ledger_payload: List[UInt8]
    var ledger_sha256: String
    try:
        ledger_payload = _encode_ledger(model, current)
        ledger_sha256 = _hash(ledger_payload)
    except error:
        raise Error(
            "unexpected_completed_authority_refusal:" + error.identifier()
        )
    var authorities = OptimizerResetAuthorityValues(
        "kamerton:configuration:1.0",
        configuration_sha256,
        _source_generation(source),
        "0x0000000000000000",
        ledger_sha256,
        _INITIALIZATION_SHA256,
        _ACTION_SHA256,
        _POLICY_SHA256,
        _PRNG_SEMANTICS_ID,
        _reset_versions(),
    )
    var coordinates: List[OptimizerResetCoordinate] = [
        OptimizerResetCoordinate(_block_number=0, _intermediate_index=1)
    ]
    var request = OptimizerResetRequest(
        coordinates, ledger_payload, authorities^
    )
    return request^


def _completed_fixture(fault: UInt8 = 0) raises -> _CompletedResetFixture:
    var model = _small_model()
    var source = _source(model)
    var optimizer = _optimizer_configuration("adamw32")
    var configuration = _reset_configuration_record(model, optimizer)
    var configuration_sha256 = _reset_configuration_sha256(model, optimizer)
    var current = _current(model, source, optimizer)
    var request = _completed_reset_request(
        model, source, current, configuration_sha256
    )
    var initialization_input = AuthenticatedInitializationInput(0)
    var outcome = _execute_cpu_reset(model, optimizer, source, current, request)
    var parameter_plan: ParameterShapePlan
    try:
        parameter_plan = ParameterShapePlan(model)
    except error:
        raise Error("unexpected_completed_plan_refusal:" + error.identifier())
    var before = _before_state_snapshot(
        model,
        parameter_plan,
        source,
        current,
        optimizer,
        configuration_sha256,
    )
    var after = _after_state_snapshot(
        parameter_plan, outcome, fault, optimizer, configuration_sha256
    )
    var diagnostic_coordinates: List[DiagnosticNeuronCoordinate] = [
        DiagnosticNeuronCoordinate(_block_number=0, _intermediate_index=1)
    ]
    var reset_plan = DiagnosticResetPlan(
        configuration_sha256,
        _INSPECTION_SHA256,
        _POLICY_SHA256,
        diagnostic_coordinates,
    )
    return _CompletedResetFixture(
        configuration^,
        configuration_sha256,
        initialization_input,
        model,
        reset_plan^,
        before^,
        after^,
    )
