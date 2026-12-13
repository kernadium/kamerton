//! Final private candidate identity, finite loss and live-owner authentication.

use std::rc::Rc;

use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::is_valid_execution_identifier;
use kamerton_cryptography::sha256_hex_eq_constant_time;

use super::{
    BurnOptimizerState, BurnTrainingError, BurnTrainingStepCandidate, CandidateLoss,
    require_parameter_plan,
};
use crate::engine::InitializedBurnEngine;

pub(super) fn require_candidate<Loss: CandidateLoss>(
    configuration: &AdmittedConfiguration,
    engine: &InitializedBurnEngine,
    optimizer_state: &Rc<BurnOptimizerState>,
    candidate: &BurnTrainingStepCandidate<Loss>,
) -> Result<(), BurnTrainingError> {
    let optimizer = configuration
        .optimizer_configuration()
        .ok_or(BurnTrainingError::MissingOptimizerConfiguration)?;
    if !sha256_hex_eq_constant_time(
        configuration.configuration_sha256(),
        &candidate.configuration_sha256,
    ) || !is_valid_execution_identifier(&candidate.batch_identity)
        || candidate.optimizer_state.optimizer_variant() != optimizer.optimizer_variant()
    {
        return Err(BurnTrainingError::CandidateMismatch);
    }
    candidate.loss.require_finite()?;
    if candidate.device != *engine.device() {
        return Err(BurnTrainingError::CandidateDeviceMismatch);
    }
    if !candidate_source_is_current(optimizer_state, candidate) {
        return Err(BurnTrainingError::CandidateOptimizerStateMismatch);
    }
    if !sha256_hex_eq_constant_time(
        candidate.parameter_registry.generation_id().as_str(),
        candidate.optimizer_state.parameter_generation_id(),
    ) {
        return Err(BurnTrainingError::CandidateGenerationMismatch);
    }
    require_parameter_plan(configuration, &candidate.parameter_registry)
}

fn candidate_source_is_current<Loss>(
    optimizer_state: &Rc<BurnOptimizerState>,
    candidate: &BurnTrainingStepCandidate<Loss>,
) -> bool {
    candidate
        .source_optimizer_state
        .upgrade()
        .is_some_and(|source| Rc::ptr_eq(&source, optimizer_state))
}
