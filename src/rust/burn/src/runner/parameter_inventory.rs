//! Complete parameter inventory authentication at native training ownership boundaries.

use super::BurnTrainingError;
use crate::engine::BurnParameterRegistry;
use kamerton_configuration::{AdmittedConfiguration, ParameterShapePlan};

pub(super) fn require_parameter_plan(
    configuration: &AdmittedConfiguration,
    registry: &BurnParameterRegistry,
) -> Result<(), BurnTrainingError> {
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let count = usize::try_from(plan.parameter_count())
        .map_err(|_error| BurnTrainingError::CandidateMismatch)?;
    if registry.len() != count {
        return Err(BurnTrainingError::CandidateMismatch);
    }
    for (index, entry) in registry.entries().iter().enumerate() {
        let expected = plan
            .descriptor(
                u64::try_from(index).map_err(|_error| BurnTrainingError::CandidateMismatch)?,
            )
            .map_err(|_error| BurnTrainingError::CandidateMismatch)?;
        if entry.canonical_name() != expected.canonical_name() || entry.shape() != expected.shape()
        {
            return Err(BurnTrainingError::CandidateMismatch);
        }
    }
    Ok(())
}
