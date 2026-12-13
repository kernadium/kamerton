//! Dump-specific mirror check over the optimizer-owned state-record validator.

use kamerton_tensorpack::TensorRecord;

use crate::optimizer::authenticate_optimizer_state_records;
use crate::runner::BurnOptimizerState;

use super::BurnOptimizerStateDumpError;

pub(super) fn authenticate_state_records(
    state: &BurnOptimizerState,
    records: &[TensorRecord],
) -> Result<(), BurnOptimizerStateDumpError> {
    let observed = authenticate_optimizer_state_records(state, records)
        .map_err(|_error| BurnOptimizerStateDumpError::AuthorityChanged)?;
    if observed == state.cohort_ages().update_count_value() {
        Ok(())
    } else {
        Err(BurnOptimizerStateDumpError::AuthorityChanged)
    }
}
