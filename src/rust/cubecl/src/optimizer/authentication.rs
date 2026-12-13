//! Complete metadata authentication of one immutable parameter source.

use kamerton_configuration::ParameterShapePlan;
use kamerton_cryptography::is_lowercase_sha256_hex;

use super::{OptimizerParameterSource, OptimizerStateError};

pub(super) fn authenticate(
    plan: &ParameterShapePlan,
    source: &(impl OptimizerParameterSource + ?Sized),
) -> Result<String, OptimizerStateError> {
    let initial_count = source.parameter_count()?;
    if initial_count != plan.parameter_count() {
        return Err(OptimizerStateError::ParameterPlanMismatch);
    }
    let initial_generation = source.parameter_generation_id()?;
    if !is_lowercase_sha256_hex(&initial_generation) {
        return Err(OptimizerStateError::InvalidParameterGenerationId);
    }
    for index in 0..plan.parameter_count() {
        let expected = plan.descriptor(index)?;
        let observed = source.descriptor(index)?;
        if expected.canonical_name() != observed.canonical_name()
            || expected.shape() != observed.shape()
        {
            return Err(OptimizerStateError::ParameterPlanMismatch);
        }
    }
    let final_generation = source.parameter_generation_id()?;
    if source.parameter_count()? != initial_count || final_generation != initial_generation {
        return Err(OptimizerStateError::ParameterSourceChanged);
    }
    Ok(initial_generation)
}
