//! Advisory reset-plan authentication, refusal, and immutability tests.

use std::cell::{Cell, RefCell};
use std::error::Error;

use super::diagnostic_test_support::CompleteEngineSnapshot;
use super::{
    DiagnosticError, DiagnosticInspection, DiagnosticInspectionRequest, DiagnosticNeuronCoordinate,
    DiagnosticResetPlanRequest, DiagnosticResetPolicy, inspect, propose_reset_plan,
};

const POLICY_IDENTITY: &str = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

#[test]
fn should_sort_and_bind_selections_when_explicit_policy_proposes_plan() -> Result<(), Box<dyn Error>>
{
    // Given: one authenticated inspection and an unsorted explicit caller policy.
    let inspection = inspected_fixture()?;
    let policy = FixedPolicy::new(POLICY_IDENTITY, vec![coordinate(0, 1), coordinate(0, 0)]);

    // When: the advisory operation validates and canonicalizes the policy output twice.
    let first = propose_reset_plan(DiagnosticResetPlanRequest::new(&inspection, &policy))?;
    let second = propose_reset_plan(DiagnosticResetPlanRequest::new(&inspection, &policy))?;

    // Then: both plans are deterministic, authenticated, sorted, and explicitly non-executing.
    assert_eq!(first, second);
    assert!(first.advisory_only());
    assert_eq!(
        first.configuration_sha256(),
        inspection.configuration_sha256()
    );
    assert_eq!(
        first.inspection_identity_sha256(),
        inspection.inspection_identity_sha256()
    );
    assert_eq!(first.policy_identity_sha256(), POLICY_IDENTITY);
    assert_eq!(first.selections(), &[coordinate(0, 0), coordinate(0, 1)]);
    assert_eq!(policy.call_count.get(), 2);
    Ok(())
}

#[test]
fn should_refuse_before_policy_execution_when_policy_identity_is_unauthenticated()
-> Result<(), Box<dyn Error>> {
    // Given: an authenticated inspection and a policy with a malformed identity.
    let inspection = inspected_fixture()?;
    let policy = FixedPolicy::new("not-a-digest", vec![coordinate(0, 0)]);

    // When: reset planning authenticates the policy boundary.
    let observed = propose_reset_plan(DiagnosticResetPlanRequest::new(&inspection, &policy));

    // Then: identity refusal wins before caller policy code can execute.
    assert_eq!(
        observed,
        Err(DiagnosticError::InvalidIdentity("diagnostic reset policy"))
    );
    assert_eq!(policy.call_count.get(), 0);
    Ok(())
}

#[test]
fn should_refuse_selection_when_policy_repeats_inspected_coordinate() -> Result<(), Box<dyn Error>>
{
    // Given: a policy that returns the same valid inspected member twice.
    let inspection = inspected_fixture()?;
    let policy = FixedPolicy::new(POLICY_IDENTITY, vec![coordinate(0, 0), coordinate(0, 0)]);

    // When: reset planning validates distinct OPT-AGE-001 block-intermediate coordinates.
    let observed = propose_reset_plan(DiagnosticResetPlanRequest::new(&inspection, &policy));

    // Then: the duplicate refuses without publishing a partial advisory plan.
    assert_eq!(observed, Err(DiagnosticError::InvalidResetSelection));
    Ok(())
}

#[test]
fn should_refuse_selection_when_policy_names_uninspected_coordinate() -> Result<(), Box<dyn Error>>
{
    // Given: a policy that names a block-intermediate member outside the inspection roster.
    let inspection = inspected_fixture()?;
    let policy = FixedPolicy::new(POLICY_IDENTITY, vec![coordinate(1, 0)]);

    // When: reset planning compares policy output with inspected per-neuron subjects.
    let observed = propose_reset_plan(DiagnosticResetPlanRequest::new(&inspection, &policy));

    // Then: an uninspected coordinate refuses before any reset material can be requested.
    assert_eq!(observed, Err(DiagnosticError::InvalidResetSelection));
    Ok(())
}

#[test]
fn should_refuse_count_before_coordinate_scan_when_policy_exceeds_neuron_roster()
-> Result<(), Box<dyn Error>> {
    // Given: two inspected neurons and a policy returning three candidate coordinates.
    let inspection = inspected_fixture()?;
    let policy = FixedPolicy::new(
        POLICY_IDENTITY,
        vec![coordinate(0, 0), coordinate(0, 1), coordinate(1, 0)],
    );

    // When: reset planning applies the finite roster bound before member validation.
    let observed = propose_reset_plan(DiagnosticResetPlanRequest::new(&inspection, &policy));

    // Then: the typed count refusal wins without producing a truncated plan.
    assert_eq!(observed, Err(DiagnosticError::ResetSelectionCountExceeded));
    Ok(())
}

#[test]
fn should_preserve_captured_selections_when_policy_storage_changes_after_proposal()
-> Result<(), Box<dyn Error>> {
    // Given: caller-owned mutable policy storage containing one inspected coordinate.
    let inspection = inspected_fixture()?;
    let policy = FixedPolicy::new(POLICY_IDENTITY, vec![coordinate(0, 1)]);
    let plan = propose_reset_plan(DiagnosticResetPlanRequest::new(&inspection, &policy))?;

    // When: the caller replaces its complete policy selection storage after planning.
    policy.selections.replace(vec![coordinate(0, 0)]);

    // Then: the plan retains private immutable values and the inspection stays unchanged.
    assert_eq!(plan.selections(), &[coordinate(0, 1)]);
    assert_eq!(
        plan.inspection_identity_sha256(),
        inspection.inspection_identity_sha256()
    );
    Ok(())
}

fn inspected_fixture() -> Result<DiagnosticInspection, Box<dyn Error>> {
    let configuration = super::diagnostic_test_support::configuration()?;
    let engine_snapshot = CompleteEngineSnapshot::new(&configuration)?;
    Ok(inspect(DiagnosticInspectionRequest::new(
        &configuration,
        &engine_snapshot,
        None,
    ))?)
}

const fn coordinate(block_number: u64, intermediate_index: u64) -> DiagnosticNeuronCoordinate {
    DiagnosticNeuronCoordinate::new(block_number, intermediate_index)
}

struct FixedPolicy {
    identity: String,
    selections: RefCell<Vec<DiagnosticNeuronCoordinate>>,
    call_count: Cell<usize>,
}

impl FixedPolicy {
    fn new(identity: &str, selections: Vec<DiagnosticNeuronCoordinate>) -> Self {
        Self {
            identity: identity.to_owned(),
            selections: RefCell::new(selections),
            call_count: Cell::new(0),
        }
    }
}

impl DiagnosticResetPolicy for FixedPolicy {
    fn policy_identity_sha256(&self) -> &str {
        &self.identity
    }

    fn select(
        &self,
        _: &DiagnosticInspection,
    ) -> Result<Vec<DiagnosticNeuronCoordinate>, DiagnosticError> {
        self.call_count.set(self.call_count.get() + 1);
        Ok(self.selections.borrow().clone())
    }
}
