"""BDD tests for advisory planning and exact completed-reset validation."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.diagnostics import (
    validate_completed_reset,
    propose_reset_plan,
    CompletedResetValidation,
    DiagnosticError,
    DiagnosticInspection,
    DiagnosticNeuronCoordinate,
    DiagnosticResetPlan,
    DiagnosticResetPolicy,
    DIAGNOSTIC_SCALAR_EXPONENTIAL_DEPENDENCY,
)
from tests.diagnostic.diagnostic_inspection_support import _inspect_complete
from tests.diagnostic.diagnostic_reset_support import (
    _ACTION_SHA256,
    _MaterialReplay,
    _NoQ8Replay,
    _SnapshotSource,
    _completed_fixture,
)


@fieldwise_init
struct _FixedPolicy(DiagnosticResetPolicy):
    var _identity: String
    var _selections: List[DiagnosticNeuronCoordinate]

    def policy_identity_sha256(self) raises DiagnosticError -> String:
        return self._identity

    def select(
        self, inspection: DiagnosticInspection
    ) raises DiagnosticError -> List[DiagnosticNeuronCoordinate]:
        _ = inspection.metric_count()
        return self._selections.copy()


def test_should_sort_and_bind_selections_when_policy_is_valid() raises:
    # Given: A complete inspection and an explicit caller policy in reverse order.
    var inspection = _inspect_complete()
    var selections: List[DiagnosticNeuronCoordinate] = [
        DiagnosticNeuronCoordinate(_block_number=0, _intermediate_index=1),
        DiagnosticNeuronCoordinate(_block_number=0, _intermediate_index=0),
    ]
    var policy = _FixedPolicy(
        _identity=(
            "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
        ),
        _selections=selections^,
    )
    # When: The public operation validates and canonicalizes policy output.
    var plan: DiagnosticResetPlan
    try:
        plan = propose_reset_plan(inspection, policy)
    except error:
        raise Error("unexpected_reset_plan_refusal:" + error.identifier())
    # Then: Output is advisory, identity-bound, sorted, and discloses host exp.
    assert_equal(plan.advisory_only(), True)
    assert_equal(
        plan.inspection_identity_sha256(),
        inspection.inspection_identity_sha256(),
    )
    assert_equal(plan.selection_count(), UInt64(2))
    var first_index: Int32
    var second_index: Int32
    try:
        first_index = plan.selection_at(0).intermediate_index()
        second_index = plan.selection_at(1).intermediate_index()
    except error:
        raise Error("unexpected_reset_selection_refusal:" + error.identifier())
    assert_equal(first_index, Int32(0))
    assert_equal(second_index, Int32(1))
    assert_equal(
        DIAGNOSTIC_SCALAR_EXPONENTIAL_DEPENDENCY,
        "host_c_abi:exp:binary64",
    )


def test_should_refuse_policy_when_selections_are_invalid() raises:
    # Given: Policies that duplicate a coordinate or name no inspected neuron.
    var inspection = _inspect_complete()
    var duplicate_values: List[DiagnosticNeuronCoordinate] = [
        DiagnosticNeuronCoordinate(_block_number=0, _intermediate_index=0),
        DiagnosticNeuronCoordinate(_block_number=0, _intermediate_index=0),
    ]
    var outside_values: List[DiagnosticNeuronCoordinate] = [
        DiagnosticNeuronCoordinate(_block_number=7, _intermediate_index=0)
    ]
    var duplicate = _FixedPolicy(
        _identity=(
            "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
        ),
        _selections=duplicate_values^,
    )
    var outside = _FixedPolicy(
        _identity=(
            "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"
        ),
        _selections=outside_values^,
    )
    # When: Each malformed policy output reaches the operation.
    var refusals = 0
    try:
        _ = propose_reset_plan(inspection, duplicate)
    except error:
        if error != DiagnosticError.invalid_reset_selection:
            raise Error("wrong_duplicate_refusal:" + error.identifier())
        refusals += 1
    try:
        _ = propose_reset_plan(inspection, outside)
    except error:
        if error != DiagnosticError.invalid_reset_selection:
            raise Error("wrong_outside_refusal:" + error.identifier())
        refusals += 1
    # Then: Neither advisory plan is published.
    assert_equal(refusals, 2)


def test_should_validate_reset_when_production_evidence_is_exact() raises:
    # Given: PRE/POST snapshots derived from the proven production reset atom.
    var fixture = _completed_fixture()
    var before = _SnapshotSource(fixture.before.copy())
    var after = _SnapshotSource(fixture.after.copy())
    var material = _MaterialReplay(
        _model=fixture.model,
        _configuration_sha256=fixture.configuration_sha256,
        _fault=False,
    )
    # When: The validator checks event, replay, parameters, moments, and cohorts.
    var receipt: CompletedResetValidation
    try:
        receipt = validate_completed_reset(
            fixture.configuration,
            fixture.initialization_input,
            fixture.configuration_sha256,
            fixture.plan,
            _ACTION_SHA256,
            before,
            after,
            material,
            _NoQ8Replay(),
        )
    except error:
        raise Error(
            "unexpected_completed_validation_refusal:" + error.identifier()
        )
    # Then: The receipt binds the exact generation transition and event digest.
    assert_equal(receipt.validated_selection_count(), UInt64(1))
    assert_equal(
        receipt.pre_parameter_generation_id(),
        fixture.before.parameter_generation_id(),
    )
    assert_equal(
        receipt.post_parameter_generation_id(),
        fixture.after.parameter_generation_id(),
    )
    assert_equal(
        receipt.reset_event_sha256(),
        fixture.after.last_reset_event().payload_sha256(),
    )


def _validation_refusal(fault: UInt8, material_fault: Bool) raises -> String:
    var fixture = _completed_fixture(fault)
    var before = _SnapshotSource(fixture.before.copy())
    var after = _SnapshotSource(fixture.after.copy())
    var material = _MaterialReplay(
        _model=fixture.model,
        _configuration_sha256=fixture.configuration_sha256,
        _fault=material_fault,
    )
    try:
        _ = validate_completed_reset(
            fixture.configuration,
            fixture.initialization_input,
            fixture.configuration_sha256,
            fixture.plan,
            _ACTION_SHA256,
            before,
            after,
            material,
            _NoQ8Replay(),
        )
    except error:
        return error.identifier()
    return "not_refused"


def test_should_refuse_first_rule_when_postcondition_is_mutated() raises:
    # Given: Independently rehashed mutations of each completed-reset evidence class.
    # When: The public validator evaluates each otherwise-authenticated snapshot.
    # Then: The exact closed rule identifies the first violated postcondition.
    assert_equal(
        _validation_refusal(1, False),
        "diagnostics.completed_reset.event_action_identity",
    )
    assert_equal(
        _validation_refusal(2, False),
        "diagnostics.completed_reset.untouched_parameter",
    )
    assert_equal(
        _validation_refusal(3, False),
        "diagnostics.completed_reset.binary32_moment_image",
    )
    assert_equal(
        _validation_refusal(4, False),
        "diagnostics.completed_reset.cohort_values",
    )
    assert_equal(
        _validation_refusal(5, False),
        "diagnostics.completed_reset.selected_parameter_material",
    )
    assert_equal(
        _validation_refusal(0, True),
        "diagnostics.completed_reset.material_replay",
    )
    assert_equal(
        _validation_refusal(6, False),
        "diagnostics.completed_reset.event_generation_binding",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
