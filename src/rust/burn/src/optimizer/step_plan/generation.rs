//! rust_burn-local framed update-generation policy, including exact explicit freeze authority.

use crate::optimizer::{OptimizerGradientSource, OptimizerStepError};
use kamerton_cryptography::Sha256;

const GENERATION_DOMAIN: &[u8] = b"kamerton.rust_burn.optim.apply_step.native.v1";

pub(super) fn derive_generation(
    configuration_sha256: &str,
    parameter_generation: &str,
    gradients: &(impl OptimizerGradientSource + ?Sized),
    state_generation: &str,
    next_update_count: u64,
    freeze: Option<&crate::optimizer::OptimizerFreezeSelection>,
) -> Result<String, OptimizerStepError> {
    let mut digest = Sha256::new();
    append_field(&mut digest, GENERATION_DOMAIN)?;
    append_field(&mut digest, configuration_sha256.as_bytes())?;
    append_field(&mut digest, parameter_generation.as_bytes())?;
    append_field(&mut digest, gradients.configuration_sha256().as_bytes())?;
    append_field(&mut digest, gradients.batch_identity().as_bytes())?;
    append_field(
        &mut digest,
        gradients.source_parameter_generation_id().as_bytes(),
    )?;
    append_field(&mut digest, state_generation.as_bytes())?;
    append_field(&mut digest, &next_update_count.to_le_bytes())?;
    if let Some(freeze) = freeze {
        append_field(&mut digest, b"explicit-cohort-freeze-v1")?;
        append_field(&mut digest, freeze.artifact_sha256().as_bytes())?;
        for ordinal in freeze.frozen_cohort_ordinals() {
            append_field(&mut digest, &ordinal.to_le_bytes())?;
        }
    }
    Ok(digest.finalize_hex())
}

fn append_field(digest: &mut Sha256, value: &[u8]) -> Result<(), OptimizerStepError> {
    let length =
        u64::try_from(value.len()).map_err(|_error| OptimizerStepError::ExtentUnrepresentable)?;
    digest.update(&length.to_le_bytes());
    digest.update(value);
    Ok(())
}
