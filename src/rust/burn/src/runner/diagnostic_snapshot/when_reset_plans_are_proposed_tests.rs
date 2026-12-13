//! rust_burn consumer tests for shared advisory reset-plan generation.

use std::error::Error;

use kamerton_configuration::OptimizerVariant;

use super::capture_diagnostic_snapshot;
use crate::backend_adapter::training_configuration;
use crate::engine::{dump_state, initialize_rocm_unregistered};
use crate::runner::BurnTrainingState;
use crate::{
    DiagnosticError, DiagnosticEvidenceDisposition, DiagnosticInspection,
    DiagnosticNeuronCoordinate, DiagnosticRawValue, DiagnosticResetPlanRequest,
    DiagnosticResetPolicy, inspect, propose_reset_plan,
};

const POLICY_IDENTITY: &str = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

#[test]
fn should_bind_observed_optimizer_evidence_when_reset_plan_is_proposed()
-> Result<(), Box<dyn Error>> {
    // Given: an actual rust_burn snapshot whose initialized first weight block has observed zero moments.
    let (state, inspection) = inspected_adam_state()?;
    let before = dump_state(state.engine())?;
    let policy = ZeroMomentPolicy::new(DiagnosticNeuronCoordinate::new(0, 0));

    // When: the caller-owned policy proposes one inspected coordinate from that observed evidence.
    let plan = propose_reset_plan(DiagnosticResetPlanRequest::new(&inspection, &policy))?;

    // Then: the shared operation binds the actual inspection and leaves resident state unchanged.
    assert_eq!(
        plan.configuration_sha256(),
        inspection.configuration_sha256()
    );
    assert_eq!(
        plan.inspection_identity_sha256(),
        inspection.inspection_identity_sha256()
    );
    assert_eq!(plan.policy_identity_sha256(), POLICY_IDENTITY);
    assert_eq!(plan.selections(), &[DiagnosticNeuronCoordinate::new(0, 0)]);
    assert_eq!(before, dump_state(state.engine())?);
    Ok(())
}

#[test]
fn should_refuse_uninspected_coordinate_when_observed_policy_selects_it()
-> Result<(), Box<dyn Error>> {
    // Given: the same real one-block rust_burn evidence and a policy naming the next absent block.
    let (state, inspection) = inspected_adam_state()?;
    let generation = state.engine().parameter_generation_id().clone();
    let policy = ZeroMomentPolicy::new(DiagnosticNeuronCoordinate::new(1, 0));

    // When: shared reset planning validates the evidence-derived selection against its roster.
    let observed = propose_reset_plan(DiagnosticResetPlanRequest::new(&inspection, &policy));

    // Then: the typed refusal publishes no plan and cannot alter live generation authority.
    assert_eq!(observed, Err(DiagnosticError::InvalidResetSelection));
    assert_eq!(state.engine().parameter_generation_id(), &generation);
    Ok(())
}

fn inspected_adam_state() -> Result<(BurnTrainingState, DiagnosticInspection), Box<dyn Error>> {
    let configuration = training_configuration(OptimizerVariant::AdamW32)?;
    let engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let state = crate::test_support::training_state(configuration, engine)?;
    let snapshot = capture_diagnostic_snapshot(&state)?;
    let inspection = inspect(snapshot.inspection_request(state.configuration()))?;
    Ok((state, inspection))
}

struct ZeroMomentPolicy {
    selection: DiagnosticNeuronCoordinate,
}

impl ZeroMomentPolicy {
    const fn new(selection: DiagnosticNeuronCoordinate) -> Self {
        Self { selection }
    }
}

impl DiagnosticResetPolicy for ZeroMomentPolicy {
    fn policy_identity_sha256(&self) -> &str {
        POLICY_IDENTITY
    }

    fn select(
        &self,
        inspection: &DiagnosticInspection,
    ) -> Result<Vec<DiagnosticNeuronCoordinate>, DiagnosticError> {
        let metric = inspection
            .metrics()
            .iter()
            .find(|metric| {
                metric.subject_id().canonical_identity() == "per_weight_block:0:0"
                    && metric.field().field_id().ends_with("moment_norms")
            })
            .ok_or(DiagnosticError::InternalContract(
                "rust_burn reset policy moment evidence",
            ))?;
        let values = metric
            .raw_numbers()
            .filter(|_| metric.disposition() == DiagnosticEvidenceDisposition::Observed)
            .ok_or(DiagnosticError::InternalContract(
                "rust_burn reset policy observed moment evidence",
            ))?
            .values();
        let observed_zero_moments = values.iter().all(
            |value| matches!(value, DiagnosticRawValue::FiniteNumber(number) if *number == 0.0),
        );
        if !observed_zero_moments || values.is_empty() {
            return Err(DiagnosticError::InternalContract(
                "rust_burn reset policy zero-moment evidence",
            ));
        }
        Ok(vec![self.selection])
    }
}
