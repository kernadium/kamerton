"""Owned optimizer completed-reset event and persisted evidence values."""

from std.collections import (
    List,
)
from kamerton_mojo.configuration import (
    OptimizerVariant,
)
from kamerton_mojo.optimizer.errors import (
    OptimizerStateError,
)
from kamerton_mojo.optimizer.persistence_types import (
    NeuronResetGenerationLedger,
)
from kamerton_mojo.optimizer.reset.reset_types import (
    OptimizerResetSelection,
)
from kamerton_mojo.configuration.record_versions import (
    RecordConsumedVersions,
)


@fieldwise_init
struct OptimizerResetEventSlice(ImplicitlyCopyable):
    """One selected reset slice and its three exact payload digests."""

    var _selection: OptimizerResetSelection
    var _up_projection_row_sha256: String
    var _gate_projection_row_sha256: String
    var _down_projection_column_sha256: String

    def selection(self) -> OptimizerResetSelection:
        return self._selection

    def up_projection_row_sha256(self) -> String:
        return self._up_projection_row_sha256

    def gate_projection_row_sha256(self) -> String:
        return self._gate_projection_row_sha256

    def down_projection_column_sha256(self) -> String:
        return self._down_projection_column_sha256


struct OptimizerResetEvent(Movable):
    """One complete OPT-AGE-001/PRNG-bound reset event."""

    var _action_identity_sha256: String
    var _initialization_event_identity_sha256: String
    var _policy_identity_sha256: String
    var _parameter_seed: String
    var _optimizer_variant: OptimizerVariant
    var _selected_slices: List[OptimizerResetEventSlice]
    var _pre_parameter_generation_id: String
    var _post_parameter_generation_id: String
    var _pre_generation_ledger_sha256: String
    var _post_generation_ledger_sha256: String
    var _record_versions: RecordConsumedVersions

    def __init__(
        out self,
        action_identity_sha256: String,
        initialization_event_identity_sha256: String,
        policy_identity_sha256: String,
        parameter_seed: String,
        optimizer_variant: OptimizerVariant,
        selected_slices: List[OptimizerResetEventSlice],
        pre_parameter_generation_id: String,
        post_parameter_generation_id: String,
        pre_generation_ledger_sha256: String,
        post_generation_ledger_sha256: String,
        record_versions: RecordConsumedVersions,
    ):
        self._action_identity_sha256 = action_identity_sha256
        self._initialization_event_identity_sha256 = (
            initialization_event_identity_sha256
        )
        self._policy_identity_sha256 = policy_identity_sha256
        self._parameter_seed = parameter_seed
        self._optimizer_variant = optimizer_variant
        self._selected_slices = selected_slices.copy()
        self._pre_parameter_generation_id = pre_parameter_generation_id
        self._post_parameter_generation_id = post_parameter_generation_id
        self._pre_generation_ledger_sha256 = pre_generation_ledger_sha256
        self._post_generation_ledger_sha256 = post_generation_ledger_sha256
        self._record_versions = record_versions

    def copy(self) raises OptimizerStateError -> Self:
        var slices = List[OptimizerResetEventSlice](
            capacity=Int(self.selected_slice_count())
        )
        for index in range(Int(self.selected_slice_count())):
            slices.append(self.selected_slice_at(UInt64(index)))
        return Self(
            self._action_identity_sha256,
            self._initialization_event_identity_sha256,
            self._policy_identity_sha256,
            self._parameter_seed,
            self._optimizer_variant,
            slices,
            self._pre_parameter_generation_id,
            self._post_parameter_generation_id,
            self._pre_generation_ledger_sha256,
            self._post_generation_ledger_sha256,
            self._record_versions,
        )

    def action_identity_sha256(self) -> String:
        return self._action_identity_sha256

    def initialization_event_identity_sha256(self) -> String:
        return self._initialization_event_identity_sha256

    def policy_identity_sha256(self) -> String:
        return self._policy_identity_sha256

    def parameter_seed(self) -> String:
        return self._parameter_seed

    def optimizer_variant(self) -> OptimizerVariant:
        return self._optimizer_variant

    def selected_slice_count(self) -> UInt64:
        return UInt64(len(self._selected_slices))

    def selected_slice_at(
        self, index: UInt64
    ) raises OptimizerStateError -> OptimizerResetEventSlice:
        if index >= self.selected_slice_count():
            raise OptimizerStateError.index_out_of_range
        return self._selected_slices[Int(index)]

    def pre_parameter_generation_id(self) -> String:
        return self._pre_parameter_generation_id

    def post_parameter_generation_id(self) -> String:
        return self._post_parameter_generation_id

    def pre_generation_ledger_sha256(self) -> String:
        return self._pre_generation_ledger_sha256

    def post_generation_ledger_sha256(self) -> String:
        return self._post_generation_ledger_sha256

    def record_versions(self) -> RecordConsumedVersions:
        return self._record_versions


struct OptimizerResetArtifactRecord(Movable):
    """Canonical serialized ledger and event artifacts for one reset."""

    var _generation_ledger_payload: List[UInt8]
    var _generation_ledger_sha256: String
    var _event: OptimizerResetEvent
    var _event_payload: List[UInt8]
    var _event_sha256: String

    def __init__(
        out self,
        generation_ledger_payload: List[UInt8],
        generation_ledger_sha256: String,
        var event: OptimizerResetEvent,
        event_payload: List[UInt8],
        event_sha256: String,
    ):
        self._generation_ledger_payload = generation_ledger_payload.copy()
        self._generation_ledger_sha256 = generation_ledger_sha256
        self._event = event^
        self._event_payload = event_payload.copy()
        self._event_sha256 = event_sha256

    def generation_ledger_payload(self) -> List[UInt8]:
        return self._generation_ledger_payload.copy()

    def generation_ledger_sha256(self) -> String:
        return self._generation_ledger_sha256

    def event(self) raises OptimizerStateError -> OptimizerResetEvent:
        return self._event.copy()

    def event_payload(self) -> List[UInt8]:
        return self._event_payload.copy()

    def event_sha256(self) -> String:
        return self._event_sha256


struct OptimizerResetEvidence(Movable):
    """Complete canonical ledger and event evidence for one reset candidate."""

    var _generation_ledger: NeuronResetGenerationLedger
    var _artifacts: OptimizerResetArtifactRecord

    def __init__(
        out self,
        var generation_ledger: NeuronResetGenerationLedger,
        generation_ledger_payload: List[UInt8],
        generation_ledger_sha256: String,
        var event: OptimizerResetEvent,
        event_payload: List[UInt8],
        event_sha256: String,
    ):
        self._generation_ledger = generation_ledger^
        self._artifacts = OptimizerResetArtifactRecord(
            generation_ledger_payload,
            generation_ledger_sha256,
            event^,
            event_payload,
            event_sha256,
        )

    def copy(self) raises OptimizerStateError -> Self:
        var ledger = self._generation_ledger.copy()
        var event = self._artifacts.event()
        return Self(
            ledger^,
            self._artifacts.generation_ledger_payload(),
            self._artifacts.generation_ledger_sha256(),
            event^,
            self._artifacts.event_payload(),
            self._artifacts.event_sha256(),
        )

    def generation_ledger(
        self,
    ) raises OptimizerStateError -> NeuronResetGenerationLedger:
        return self._generation_ledger.copy()

    def reset_artifacts(
        ref self,
    ) -> ref[self._artifacts] OptimizerResetArtifactRecord:
        return self._artifacts
