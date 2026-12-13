//! Immutable request-local selection of complete frozen OPT-AGE-001 update cohorts.

use kamerton_configuration::ModelConfiguration;
use kamerton_contracts::v1::CohortFreezeSelection;

use super::{CohortLayout, OptimizerStepError};

/// One canonical sorted set of complete frozen update-cohort ordinals.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerFreezeSelection {
    pub(super) layout: CohortLayout,
    pub(super) selection: CohortFreezeSelection,
}

impl OptimizerFreezeSelection {
    /// Authenticates one sorted unique selection against the model-owned cohort layout.
    ///
    /// An empty selection keeps every cohort active.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal when an ordinal is out of range, duplicated, unordered, or cannot
    /// be retained within the target resource domain.
    pub fn new(
        model: &ModelConfiguration,
        frozen_cohort_ordinals: &[u64],
    ) -> Result<Self, OptimizerStepError> {
        let layout = CohortLayout::derive_from_model(model)?;
        let selection = CohortFreezeSelection::new(layout.cohort_count(), frozen_cohort_ordinals)?;
        Ok(Self { layout, selection })
    }
}
