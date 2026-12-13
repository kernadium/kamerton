"""Side-effect-free, caller-policy-owned diagnostic reset planning."""

from std.collections import List

from kamerton_mojo.configuration.canonical_json import _insertion_sort
from kamerton_mojo.diagnostics.errors import DiagnosticError
from kamerton_mojo.diagnostics.metric_values import (
    DiagnosticInspection,
)
from kamerton_mojo.diagnostics.types import (
    DiagnosticLevel,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256


@fieldwise_init
struct DiagnosticNeuronCoordinate(Equatable, ImplicitlyCopyable):
    """One nonnegative GRAPH-001 intermediate-unit coordinate."""

    var _block_number: Int32
    var _intermediate_index: Int32

    @staticmethod
    def create(
        block_number: Int32, intermediate_index: Int32
    ) raises DiagnosticError -> Self:
        if block_number < 0 or intermediate_index < 0:
            raise DiagnosticError.invalid_reset_selection
        return Self(
            _block_number=block_number,
            _intermediate_index=intermediate_index,
        )

    def block_number(self) -> Int32:
        return self._block_number

    def intermediate_index(self) -> Int32:
        return self._intermediate_index


trait DiagnosticResetPolicy:
    """Caller-owned judgment; diagnostics supplies no hidden threshold."""

    def policy_identity_sha256(self) raises DiagnosticError -> String:
        ...

    def select(
        self, inspection: DiagnosticInspection
    ) raises DiagnosticError -> List[DiagnosticNeuronCoordinate]:
        ...


struct DiagnosticResetPlan(Movable):
    """Immutable advisory selections bound to inspection and policy identities."""

    var _configuration_sha256: String
    var _inspection_identity_sha256: String
    var _policy_identity_sha256: String
    var _selections: List[DiagnosticNeuronCoordinate]

    def __init__(
        out self,
        configuration_sha256: String,
        inspection_identity_sha256: String,
        policy_identity_sha256: String,
        selections: List[DiagnosticNeuronCoordinate],
    ):
        self._configuration_sha256 = configuration_sha256
        self._inspection_identity_sha256 = inspection_identity_sha256
        self._policy_identity_sha256 = policy_identity_sha256
        self._selections = selections.copy()

    def copy(self) -> Self:
        return Self(
            self._configuration_sha256,
            self._inspection_identity_sha256,
            self._policy_identity_sha256,
            self._selections,
        )

    def advisory_only(self) -> Bool:
        return True

    def configuration_sha256(self) -> String:
        return self._configuration_sha256

    def inspection_identity_sha256(self) -> String:
        return self._inspection_identity_sha256

    def policy_identity_sha256(self) -> String:
        return self._policy_identity_sha256

    def selection_count(self) -> UInt64:
        return UInt64(len(self._selections))

    def selection_at(
        self, index: UInt64
    ) raises DiagnosticError -> DiagnosticNeuronCoordinate:
        if index >= self.selection_count():
            raise DiagnosticError.invalid_reset_selection
        return self._selections[Int(index)]


def _coordinate_before(
    left: DiagnosticNeuronCoordinate, right: DiagnosticNeuronCoordinate
) -> Bool:
    return left.block_number() < right.block_number() or (
        left.block_number() == right.block_number()
        and left.intermediate_index() < right.intermediate_index()
    )


def _is_inspected_neuron(
    inspection: DiagnosticInspection, candidate: DiagnosticNeuronCoordinate
) raises DiagnosticError -> Bool:
    for metric_index in range(Int(inspection.metric_count())):
        var subject = inspection.metric_at(UInt64(metric_index)).subject()
        if subject.level() != DiagnosticLevel.per_neuron:
            continue
        if (
            subject.primary_ordinal() == candidate.block_number()
            and subject.member_ordinal() == candidate.intermediate_index()
        ):
            return True
    return False


def _sort_coordinates(mut values: List[DiagnosticNeuronCoordinate]):
    # Canonical lexicographic insertion sort; policy order is never authority.
    _insertion_sort[DiagnosticNeuronCoordinate, _coordinate_before](values)


def propose_reset_plan[
    Policy: DiagnosticResetPolicy
](
    inspection: DiagnosticInspection, policy: Policy
) raises DiagnosticError -> DiagnosticResetPlan:
    """Validate and canonicalize policy output without mutating engine state."""

    var policy_identity = policy.policy_identity_sha256()
    if not _is_lowercase_sha256(policy_identity):
        raise DiagnosticError.invalid_reset_policy
    var proposed: List[DiagnosticNeuronCoordinate]
    try:
        proposed = policy.select(inspection)
    except _:
        raise DiagnosticError.invalid_reset_policy
    for index in range(len(proposed)):
        if not _is_inspected_neuron(inspection, proposed[index]):
            raise DiagnosticError.invalid_reset_selection
        for prior_index in range(index):
            if proposed[prior_index] == proposed[index]:
                raise DiagnosticError.invalid_reset_selection
    _sort_coordinates(proposed)
    return DiagnosticResetPlan(
        inspection.configuration_sha256(),
        inspection.inspection_identity_sha256(),
        policy_identity,
        proposed,
    )
