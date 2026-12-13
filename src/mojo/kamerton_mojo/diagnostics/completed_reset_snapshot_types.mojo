"""Owned completed-reset event and aggregate state snapshots."""

from std.collections import List
from kamerton_mojo.diagnostics.completed_reset_payload_types import (
    CompletedResetParameterSnapshot,
    CompletedResetCohortSnapshot,
    CompletedResetLedgerSnapshot,
)


@fieldwise_init
struct CompletedResetEventSliceSnapshot(Equatable, ImplicitlyCopyable):
    """One replayable selected slice without optimizer-owned types."""

    var _block_number: Int32
    var _intermediate_index: Int32
    var _update_cohort_ordinal: UInt64
    var _reset_generation: UInt32
    var _up_projection_row_sha256: String
    var _gate_projection_row_sha256: String
    var _down_projection_column_sha256: String

    def block_number(self) -> Int32:
        return self._block_number

    def intermediate_index(self) -> Int32:
        return self._intermediate_index

    def update_cohort_ordinal(self) -> UInt64:
        return self._update_cohort_ordinal

    def reset_generation(self) -> UInt32:
        return self._reset_generation

    def up_projection_row_sha256(self) -> String:
        return self._up_projection_row_sha256

    def gate_projection_row_sha256(self) -> String:
        return self._gate_projection_row_sha256

    def down_projection_column_sha256(self) -> String:
        return self._down_projection_column_sha256


struct CompletedResetEventSnapshot(Movable):
    """Reset-event fields plus authenticated canonical event bytes."""

    var _action_identity_sha256: String
    var _initialization_identity_sha256: String
    var _policy_identity_sha256: String
    var _parameter_seed: String
    var _optimizer_variant_id: String
    var _selected_slices: List[CompletedResetEventSliceSnapshot]
    var _pre_parameter_generation_id: String
    var _post_parameter_generation_id: String
    var _pre_ledger_sha256: String
    var _post_ledger_sha256: String
    var _canonical_payload: List[UInt8]
    var _payload_sha256: String

    def __init__(
        out self,
        action_identity_sha256: String,
        initialization_identity_sha256: String,
        policy_identity_sha256: String,
        parameter_seed: String,
        optimizer_variant_id: String,
        selected_slices: List[CompletedResetEventSliceSnapshot],
        pre_parameter_generation_id: String,
        post_parameter_generation_id: String,
        pre_ledger_sha256: String,
        post_ledger_sha256: String,
        canonical_payload: List[UInt8],
        payload_sha256: String,
    ):
        self._action_identity_sha256 = action_identity_sha256
        self._initialization_identity_sha256 = initialization_identity_sha256
        self._policy_identity_sha256 = policy_identity_sha256
        self._parameter_seed = parameter_seed
        self._optimizer_variant_id = optimizer_variant_id
        self._selected_slices = selected_slices.copy()
        self._pre_parameter_generation_id = pre_parameter_generation_id
        self._post_parameter_generation_id = post_parameter_generation_id
        self._pre_ledger_sha256 = pre_ledger_sha256
        self._post_ledger_sha256 = post_ledger_sha256
        self._canonical_payload = canonical_payload.copy()
        self._payload_sha256 = payload_sha256

    def copy(self) -> Self:
        return Self(
            self._action_identity_sha256,
            self._initialization_identity_sha256,
            self._policy_identity_sha256,
            self._parameter_seed,
            self._optimizer_variant_id,
            self._selected_slices,
            self._pre_parameter_generation_id,
            self._post_parameter_generation_id,
            self._pre_ledger_sha256,
            self._post_ledger_sha256,
            self._canonical_payload,
            self._payload_sha256,
        )

    def action_identity_sha256(self) -> String:
        return self._action_identity_sha256

    def initialization_identity_sha256(self) -> String:
        return self._initialization_identity_sha256

    def policy_identity_sha256(self) -> String:
        return self._policy_identity_sha256

    def parameter_seed(self) -> String:
        return self._parameter_seed

    def optimizer_variant_id(self) -> String:
        return self._optimizer_variant_id

    def selected_slice_count(self) -> UInt64:
        return UInt64(len(self._selected_slices))

    def selected_slice_at(
        self, index: UInt64
    ) -> CompletedResetEventSliceSnapshot:
        return self._selected_slices[Int(index)]

    def pre_parameter_generation_id(self) -> String:
        return self._pre_parameter_generation_id

    def post_parameter_generation_id(self) -> String:
        return self._post_parameter_generation_id

    def pre_ledger_sha256(self) -> String:
        return self._pre_ledger_sha256

    def post_ledger_sha256(self) -> String:
        return self._post_ledger_sha256

    def canonical_payload(self) -> List[UInt8]:
        return self._canonical_payload.copy()

    def payload_sha256(self) -> String:
        return self._payload_sha256


struct CompletedResetStateSnapshot(Movable):
    """Complete diagnostics-owned PRE or POST reset state."""

    var _schema: String
    var _configuration_sha256: String
    var _parameter_generation_id: String
    var _optimizer_variant_id: String
    var _parameters: List[CompletedResetParameterSnapshot]
    var _cohorts: CompletedResetCohortSnapshot
    var _ledger: CompletedResetLedgerSnapshot
    var _last_reset_event: Optional[CompletedResetEventSnapshot]

    def __init__(
        out self,
        schema: String,
        configuration_sha256: String,
        parameter_generation_id: String,
        optimizer_variant_id: String,
        var parameters: List[CompletedResetParameterSnapshot],
        var cohorts: CompletedResetCohortSnapshot,
        var ledger: CompletedResetLedgerSnapshot,
        var last_reset_event: Optional[CompletedResetEventSnapshot],
    ):
        self._schema = schema
        self._configuration_sha256 = configuration_sha256
        self._parameter_generation_id = parameter_generation_id
        self._optimizer_variant_id = optimizer_variant_id
        self._parameters = parameters^
        self._cohorts = cohorts^
        self._ledger = ledger^
        self._last_reset_event = last_reset_event^

    def copy(self) -> Self:
        var parameters = List[CompletedResetParameterSnapshot](
            capacity=len(self._parameters)
        )
        for index in range(len(self._parameters)):
            parameters.append(self._parameters[index].copy())
        var cohorts = self._cohorts.copy()
        var ledger = self._ledger.copy()
        var event = Optional[CompletedResetEventSnapshot]()
        if self._last_reset_event:
            var copied_event = self._last_reset_event.value().copy()
            event = Optional[CompletedResetEventSnapshot](copied_event^)
        return Self(
            self._schema,
            self._configuration_sha256,
            self._parameter_generation_id,
            self._optimizer_variant_id,
            parameters^,
            cohorts^,
            ledger^,
            event^,
        )

    def schema(self) -> String:
        return self._schema

    def configuration_sha256(self) -> String:
        return self._configuration_sha256

    def parameter_generation_id(self) -> String:
        return self._parameter_generation_id

    def optimizer_variant_id(self) -> String:
        return self._optimizer_variant_id

    def parameter_count(self) -> UInt64:
        return UInt64(len(self._parameters))

    def parameter_at(self, index: UInt64) -> CompletedResetParameterSnapshot:
        return self._parameters[Int(index)].copy()

    def cohorts(self) -> CompletedResetCohortSnapshot:
        return self._cohorts.copy()

    def ledger(self) -> CompletedResetLedgerSnapshot:
        return self._ledger.copy()

    def has_last_reset_event(self) -> Bool:
        return Bool(self._last_reset_event)

    def last_reset_event(self) -> CompletedResetEventSnapshot:
        return self._last_reset_event.value().copy()
