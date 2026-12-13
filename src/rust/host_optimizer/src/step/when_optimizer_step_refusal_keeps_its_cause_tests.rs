//! Behavior tests for optimizer-step refusals that wrap a typed boundary cause.

use std::error::Error as _;

use kamerton_contracts::v1::CohortFreezeSelectionError;

use super::{
    OptimizerGradientSourceError, OptimizerStateCodecError, OptimizerStateError,
    OptimizerStepError, ParameterSourceError,
};
use crate::configuration::ConfigurationError;
use crate::resident::ResidentLayoutError;

#[test]
fn should_keep_the_parameter_state_cause_when_a_step_input_is_refused() {
    // Given: an authentication refusal of the configuration-owned plan.
    let plan = ConfigurationError::Authentication("model digest");

    // When: refusals of the parameter state, its source, the plan, and the layout reach the step,
    // and each step refusal is rendered and its cause is inspected.
    let refusals = [
        OptimizerStepError::from(OptimizerStateError::InvalidParameterGenerationId),
        OptimizerStepError::from(ParameterSourceError::Unavailable),
        OptimizerStepError::from(plan),
        OptimizerStepError::from(ResidentLayoutError::ExtentUnrepresentable),
        OptimizerStepError::from(ResidentLayoutError::ParameterPlanMismatch),
        OptimizerStepError::from(ResidentLayoutError::AllocationFailed),
    ];
    let observed = refusals.each_ref().map(|refusal| {
        let cause = refusal.source().and_then(|cause| cause.downcast_ref());
        (refusal.to_string(), cause.copied())
    });

    // Then: every refusal names the parameter-state boundary and keeps the typed state cause.
    let causes = [
        OptimizerStateError::InvalidParameterGenerationId,
        OptimizerStateError::ParameterSource(ParameterSourceError::Unavailable),
        OptimizerStateError::Configuration(plan),
        OptimizerStateError::ExtentUnrepresentable,
        OptimizerStateError::ParameterPlanMismatch,
        OptimizerStateError::AllocationFailed,
    ];
    assert_eq!(refusals, causes.map(OptimizerStepError::ParameterState));
    let expected = causes.map(|cause| (format!("parameter state refused: {cause}"), Some(cause)));
    assert_eq!(observed, expected);
}

#[test]
fn should_keep_the_checkpoint_or_gradient_cause_when_a_step_source_is_refused() {
    // Given: a malformed checkpoint descriptor and an unavailable gradient source.
    let checkpoint = OptimizerStateCodecError::InvalidDescriptor;

    // When: both are raised through the optimizer-step boundary.
    let state_refusal = OptimizerStepError::from(checkpoint.clone());
    let gradient_refusal = OptimizerStepError::from(OptimizerGradientSourceError);

    // Then: each message names its boundary and the typed cause stays inspectable.
    assert_eq!(
        state_refusal.to_string(),
        format!("optimizer state refused: {checkpoint}")
    );
    assert_eq!(
        state_refusal
            .source()
            .and_then(|cause| cause.downcast_ref()),
        Some(&checkpoint)
    );
    assert_eq!(
        gradient_refusal.to_string(),
        "gradient source refused: optimizer gradient source is unavailable"
    );
    assert_eq!(
        gradient_refusal
            .source()
            .and_then(|cause| cause.downcast_ref()),
        Some(&OptimizerGradientSourceError)
    );
}

#[test]
fn should_report_freeze_selection_refusals_as_step_leaves_when_cohorts_are_selected() {
    // Given: both refusals of the shared cohort freeze-selection contract.
    let refusals = [
        CohortFreezeSelectionError::InvalidSelection,
        CohortFreezeSelectionError::AllocationFailed,
    ];

    // When: the optimizer step adopts them.
    let observed = refusals.map(OptimizerStepError::from);

    // Then: they become the matching leaf step refusals without inventing a cause.
    assert_eq!(
        observed,
        [
            OptimizerStepError::InvalidFreezeSelection,
            OptimizerStepError::AllocationFailed
        ]
    );
    assert!(observed.iter().all(|refusal| refusal.source().is_none()));
}
