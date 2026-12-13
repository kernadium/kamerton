//! Host-owned authentication of immutable q8 program constants.

use kamerton_dtypes::BlockwiseQ8MomentKind;

use super::OptimizerStepError;

pub(crate) fn authenticated_codebook(
    kind: BlockwiseQ8MomentKind,
) -> Result<[f32; 256], OptimizerStepError> {
    kamerton_host_optimizer::authenticated_q8_codebook(kind)
        .copied()
        .map_err(|_| OptimizerStepError::Q8CodebookAuthenticationFailed)
}
