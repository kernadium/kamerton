//! Immutable request-local selection of complete frozen OPT-AGE-001 update cohorts.

use kamerton_contracts::v1::CohortFreezeSelection;

use crate::configuration::ParameterShapePlan;

use super::OptimizerStepError;
use super::cohort_layout::CohortLayout;

/// One canonical sorted set of complete frozen update-cohort ordinals.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerFreezeSelection {
    layout: CohortLayout,
    selection: CohortFreezeSelection,
}

impl OptimizerFreezeSelection {
    /// Authenticates one sorted unique selection against the complete graph-owned layout.
    ///
    /// An empty selection keeps every cohort active.
    ///
    /// # Errors
    ///
    /// Returns a typed refusal when an ordinal is out of range, duplicated, unordered, or cannot
    /// be retained within the target resource domain.
    pub fn new(
        plan: &ParameterShapePlan,
        frozen_cohort_ordinals: &[u64],
    ) -> Result<Self, OptimizerStepError> {
        let layout = CohortLayout::derive(plan)?;
        let selection = CohortFreezeSelection::new(layout.cohort_count(), frozen_cohort_ordinals)?;
        Ok(Self { layout, selection })
    }

    /// Returns the canonical sorted frozen ordinals.
    #[must_use]
    pub fn frozen_cohort_ordinals(&self) -> &[u64] {
        self.selection.ordinals()
    }

    pub(super) fn require_layout(&self, layout: CohortLayout) -> Result<(), OptimizerStepError> {
        (self.layout == layout)
            .then_some(())
            .ok_or(OptimizerStepError::InvalidFreezeSelection)
    }

    pub(super) fn is_frozen(&self, ordinal: u64) -> Result<bool, OptimizerStepError> {
        Ok(self.selection.is_frozen(ordinal)?)
    }
}
