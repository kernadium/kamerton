//! Backend-free typed execution port for one private resident rust_burn optimizer candidate.

use super::{
    OptimizerCohortSlice, OptimizerStateAllocationAuthority, OptimizerStepError,
    OptimizerStepScalars,
};

pub(crate) struct OptimizerAgeTransitionRequest<'state, Allocation> {
    pub(crate) active_cohorts: Option<&'state [u8]>,
    pub(crate) current_first: &'state Allocation,
    pub(crate) current_second: &'state Allocation,
    pub(crate) current_count: &'state Allocation,
    pub(crate) expected_count: u64,
    pub(crate) scalars: OptimizerStepScalars,
}

pub(crate) struct OptimizerAgeTransitionReceipt<Allocation, Status> {
    pub(crate) first_beta_product: Allocation,
    pub(crate) second_beta_product: Allocation,
    pub(crate) update_count: Allocation,
    pub(crate) status: Status,
}

pub(crate) struct OptimizerBinary32TransitionRequest<'state, Allocation> {
    pub(crate) active_cohorts: Option<&'state [u8]>,
    pub(crate) parameter_index: usize,
    pub(crate) current_first: &'state Allocation,
    pub(crate) current_second: &'state Allocation,
    pub(crate) next_first_products: &'state Allocation,
    pub(crate) next_second_products: &'state Allocation,
    pub(crate) cohort: OptimizerCohortSlice,
    pub(crate) scalars: OptimizerStepScalars,
    pub(crate) decayable: bool,
}

pub(crate) struct OptimizerBinary32TransitionReceipt<Allocation, Status> {
    pub(crate) parameter: Allocation,
    pub(crate) first_moment: Allocation,
    pub(crate) second_moment: Allocation,
    pub(crate) status: Status,
}

pub(crate) struct OptimizerQ8TransitionRequest<'state, Allocation> {
    pub(crate) active_cohorts: Option<&'state [u8]>,
    pub(crate) parameter_index: usize,
    pub(crate) current_first_code: &'state Allocation,
    pub(crate) current_first_scale: &'state Allocation,
    pub(crate) current_second_code: &'state Allocation,
    pub(crate) current_second_scale: &'state Allocation,
    pub(crate) next_first_products: &'state Allocation,
    pub(crate) next_second_products: &'state Allocation,
    pub(crate) signed_codebook: &'state [f32; 256],
    pub(crate) unsigned_codebook: &'state [f32; 256],
    pub(crate) cohort: OptimizerCohortSlice,
    pub(crate) scalars: OptimizerStepScalars,
    pub(crate) decayable: bool,
}

pub(crate) struct OptimizerQ8TransitionReceipt<Allocation, Status> {
    pub(crate) parameter: Allocation,
    pub(crate) first_code: Allocation,
    pub(crate) first_scale: Allocation,
    pub(crate) second_code: Allocation,
    pub(crate) second_scale: Allocation,
    pub(crate) status: Status,
}

/// Consumer-owned execution boundary over already-authenticated resident views.
///
/// The host optimizer selects representation, cohort, decay, and scalar policy. Implementations
/// only unwrap exact views, invoke the fixed rust_burn program, and authenticate bounded receipts.
pub(crate) trait OptimizerStepDevicePort {
    type Allocation;
    type Status;

    fn authority(&self) -> Result<OptimizerStateAllocationAuthority, OptimizerStepError>;

    fn advance_ages(
        &self,
        request: OptimizerAgeTransitionRequest<'_, Self::Allocation>,
    ) -> Result<OptimizerAgeTransitionReceipt<Self::Allocation, Self::Status>, OptimizerStepError>;

    fn apply_binary32_rank_one(
        &self,
        request: OptimizerBinary32TransitionRequest<'_, Self::Allocation>,
    ) -> Result<
        OptimizerBinary32TransitionReceipt<Self::Allocation, Self::Status>,
        OptimizerStepError,
    >;

    fn apply_binary32_rank_two(
        &self,
        request: OptimizerBinary32TransitionRequest<'_, Self::Allocation>,
    ) -> Result<
        OptimizerBinary32TransitionReceipt<Self::Allocation, Self::Status>,
        OptimizerStepError,
    >;

    fn apply_q8_rank_two(
        &self,
        request: OptimizerQ8TransitionRequest<'_, Self::Allocation>,
    ) -> Result<OptimizerQ8TransitionReceipt<Self::Allocation, Self::Status>, OptimizerStepError>;

    fn complete(
        &self,
        statuses: Box<[Self::Status]>,
        update_count: &Self::Allocation,
        expected_count: u64,
    ) -> Result<(), OptimizerStepError>;

    /// One resident conjunction; never materializes gradients or intermediate flags.
    fn aggregate_status(&self, statuses: &[Self::Status]) -> Self::Status;

    /// Whole-step device-data gate over a private parameter candidate.
    fn gate_parameter(
        &self,
        index: usize,
        next: &mut Self::Allocation,
        status: &Self::Status,
    ) -> Result<(), OptimizerStepError>;

    /// The same device-data gate over moments, scales, codes and cohort ages.
    fn gate_state(
        &self,
        next: &mut Self::Allocation,
        current: &Self::Allocation,
        status: &Self::Status,
    ) -> Result<(), OptimizerStepError>;
}
