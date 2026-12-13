//! rust_burn-owned model binding for the shared complete-cohort selection representation.

use super::OptimizerStepError;
use kamerton_configuration::ModelConfiguration;
use kamerton_contracts::v1::{CohortFreezeSelection, CohortFreezeSelectionError};
use kamerton_cryptography::is_lowercase_sha256_hex;
use kamerton_host_optimizer::resident::cohort_count;

/// An authenticated request-local freeze value bound to one exact model and artifact digest.
#[derive(Clone, Debug, PartialEq)]
pub struct OptimizerFreezeSelection {
    model: ModelConfiguration,
    selection: CohortFreezeSelection,
    artifact_sha256: String,
}

impl OptimizerFreezeSelection {
    /// Captures the complete sorted cohort set and already-authenticated artifact identity.
    ///
    /// # Errors
    /// Refuses malformed identity/selection or allocation failure before any device work.
    pub fn new(
        model: &ModelConfiguration,
        ordinals: &[u64],
        artifact_sha256: &str,
    ) -> Result<Self, OptimizerStepError> {
        if !is_lowercase_sha256_hex(artifact_sha256) {
            return Err(OptimizerStepError::InvalidAuthorityIdentity);
        }
        let count = cohort_count(model).map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
        let selection =
            CohortFreezeSelection::new(count, ordinals).map_err(|error| match error {
                CohortFreezeSelectionError::InvalidSelection => {
                    OptimizerStepError::InvalidFreezeSelection
                }
                CohortFreezeSelectionError::AllocationFailed => {
                    OptimizerStepError::AllocationFailed
                }
            })?;
        Ok(Self {
            model: *model,
            selection,
            artifact_sha256: artifact_sha256.into(),
        })
    }

    /// Returns the immutable complete-cohort ordinal set.
    #[must_use]
    pub fn frozen_cohort_ordinals(&self) -> &[u64] {
        self.selection.ordinals()
    }

    pub(crate) fn require_model(
        &self,
        model: &ModelConfiguration,
    ) -> Result<(), OptimizerStepError> {
        if self.model == *model {
            Ok(())
        } else {
            Err(OptimizerStepError::InvalidFreezeSelection)
        }
    }

    pub(crate) fn artifact_sha256(&self) -> &str {
        &self.artifact_sha256
    }

    pub(crate) fn active_mask(&self) -> Result<Vec<u8>, OptimizerStepError> {
        let count = usize::try_from(self.selection.cohort_count())
            .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
        let mut mask = Vec::new();
        mask.try_reserve_exact(count)
            .map_err(|_| OptimizerStepError::AllocationFailed)?;
        mask.resize(count, 1);
        for &ordinal in self.selection.ordinals() {
            mask[usize::try_from(ordinal)
                .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?] = 0;
        }
        Ok(mask)
    }
}
