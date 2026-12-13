//! Optimizer-owned resident state containers parameterized by one adapter allocation.

pub use kamerton_host_optimizer::resident::{
    OptimizerBlockwiseQ8MomentState, OptimizerMomentState, OptimizerMomentStorageKind,
    OptimizerParameterMomentState, OptimizerStateTensor,
};
use kamerton_host_optimizer::resident::{ResidentCohortAgeState, ResidentOptimizerState};

/// Complete dense OPT-AGE-001 allocations and root update receipt.
#[derive(Debug)]
pub struct OptimizerCohortAgeState<Allocation> {
    pub(super) tensors: ResidentCohortAgeState<Allocation>,
    update_count_value: u64,
}

impl<Allocation> OptimizerCohortAgeState<Allocation> {
    pub(crate) const fn new(
        tensors: ResidentCohortAgeState<Allocation>,
        update_count_value: u64,
    ) -> Self {
        Self {
            tensors,
            update_count_value,
        }
    }

    /// Returns `C = 2*D + L*(D+F) + O`.
    #[must_use]
    pub const fn cohort_count(&self) -> u64 {
        self.tensors.cohort_count()
    }

    /// Returns the dense fresh first-beta product tensor.
    #[must_use]
    pub const fn first_beta_product(&self) -> &OptimizerStateTensor<Allocation> {
        self.tensors.first_beta_product()
    }

    /// Returns the dense fresh second-beta product tensor.
    #[must_use]
    pub const fn second_beta_product(&self) -> &OptimizerStateTensor<Allocation> {
        self.tensors.second_beta_product()
    }

    /// Returns the rank-zero root update-count tensor.
    #[must_use]
    pub const fn update_count(&self) -> &OptimizerStateTensor<Allocation> {
        self.tensors.update_count()
    }

    /// Returns the host-authenticated mirror of the rank-zero update receipt.
    ///
    /// The adapter validates this value against the device scalar at each apply boundary. It is
    /// retained so the host can derive a post-step generation without parameter payload readback.
    #[must_use]
    pub const fn update_count_value(&self) -> u64 {
        self.update_count_value
    }
}

/// Complete optimizer-owned state bound to one configuration and parameter generation.
pub type OptimizerState<Allocation> =
    ResidentOptimizerState<Allocation, OptimizerCohortAgeState<Allocation>>;
