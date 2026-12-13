//! Authenticate the exact protected codebooks before any q8 transition.

use kamerton_dtypes::BlockwiseQ8MomentKind;

use super::AuthenticatedQ8Codebooks;
use crate::optimizer::{OptimizerState, OptimizerStepError, authenticated_codebook};

pub(super) fn authenticate_codebooks_if_required<Allocation>(
    state: &OptimizerState<Allocation>,
) -> Result<Option<AuthenticatedQ8Codebooks>, OptimizerStepError> {
    if state.parameter_states().iter().any(|parameter| {
        parameter.first_moment().blockwise_q8().is_some()
            || parameter.second_moment().blockwise_q8().is_some()
    }) {
        return Ok(Some((
            authenticated_codebook(BlockwiseQ8MomentKind::First)?,
            authenticated_codebook(BlockwiseQ8MomentKind::Second)?,
        )));
    }
    Ok(None)
}
