"""Immutable optimizer reset external authority and action request values."""

from std.collections import (
    List,
)
from kamerton_mojo.optimizer.errors import (
    OptimizerStateError,
)
from kamerton_mojo.optimizer.reset.reset_types import (
    OptimizerResetCoordinate,
)
from kamerton_mojo.configuration.record_versions import (
    RecordConsumedVersions,
)


struct OptimizerResetAuthorityValues(Movable):
    """External identities authenticated for one explicit reset action."""

    var _configuration_identity: String
    var _configuration_sha256: String
    var _current_parameter_generation_id: String
    var _parameter_seed_identity: String
    var _generation_ledger_sha256: String
    var _initialization_event_identity_sha256: String
    var _action_identity_sha256: String
    var _policy_identity_sha256: String
    var _prng_semantics_id: String
    var _record_versions: RecordConsumedVersions

    def __init__(
        out self,
        configuration_identity: String,
        configuration_sha256: String,
        current_parameter_generation_id: String,
        parameter_seed_identity: String,
        generation_ledger_sha256: String,
        initialization_event_identity_sha256: String,
        action_identity_sha256: String,
        policy_identity_sha256: String,
        prng_semantics_id: String,
        record_versions: RecordConsumedVersions,
    ):
        self._configuration_identity = configuration_identity
        self._configuration_sha256 = configuration_sha256
        self._current_parameter_generation_id = current_parameter_generation_id
        self._parameter_seed_identity = parameter_seed_identity
        self._generation_ledger_sha256 = generation_ledger_sha256
        self._initialization_event_identity_sha256 = (
            initialization_event_identity_sha256
        )
        self._action_identity_sha256 = action_identity_sha256
        self._policy_identity_sha256 = policy_identity_sha256
        self._prng_semantics_id = prng_semantics_id
        self._record_versions = record_versions

    def copy(self) -> Self:
        return Self(
            self._configuration_identity,
            self._configuration_sha256,
            self._current_parameter_generation_id,
            self._parameter_seed_identity,
            self._generation_ledger_sha256,
            self._initialization_event_identity_sha256,
            self._action_identity_sha256,
            self._policy_identity_sha256,
            self._prng_semantics_id,
            self._record_versions,
        )

    def configuration_identity(self) -> String:
        return self._configuration_identity

    def configuration_sha256(self) -> String:
        return self._configuration_sha256

    def current_parameter_generation_id(self) -> String:
        return self._current_parameter_generation_id

    def parameter_seed_identity(self) -> String:
        return self._parameter_seed_identity

    def generation_ledger_sha256(self) -> String:
        return self._generation_ledger_sha256

    def initialization_event_identity_sha256(self) -> String:
        return self._initialization_event_identity_sha256

    def action_identity_sha256(self) -> String:
        return self._action_identity_sha256

    def has_policy_identity(self) -> Bool:
        return len(self._policy_identity_sha256.as_bytes()) != 0

    def policy_identity_sha256(self) -> String:
        return self._policy_identity_sha256

    def prng_semantics_id(self) -> String:
        return self._prng_semantics_id

    def record_versions(self) -> RecordConsumedVersions:
        return self._record_versions


struct OptimizerResetRequest(Movable):
    """Complete immutable selections, current-ledger bytes, and authorities."""

    var _selected_coordinates: List[OptimizerResetCoordinate]
    var _generation_ledger_payload: List[UInt8]
    var _authorities: OptimizerResetAuthorityValues

    def __init__(
        out self,
        selected_coordinates: List[OptimizerResetCoordinate],
        generation_ledger_payload: List[UInt8],
        var authorities: OptimizerResetAuthorityValues,
    ):
        self._selected_coordinates = selected_coordinates.copy()
        self._generation_ledger_payload = generation_ledger_payload.copy()
        self._authorities = authorities^

    def selected_coordinate_count(self) -> UInt64:
        return UInt64(len(self._selected_coordinates))

    def selected_coordinate_at(
        self, index: UInt64
    ) raises OptimizerStateError -> OptimizerResetCoordinate:
        if index >= self.selected_coordinate_count():
            raise OptimizerStateError.index_out_of_range
        return self._selected_coordinates[Int(index)]

    def generation_ledger_payload(self) -> List[UInt8]:
        return self._generation_ledger_payload.copy()

    def authorities(self) -> OptimizerResetAuthorityValues:
        return self._authorities.copy()
