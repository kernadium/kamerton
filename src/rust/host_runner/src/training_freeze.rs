//! Existing closed freeze-selection leaf, authenticated by ordinary input admission.

use super::operation_error::OperationFailure;
use crate::configuration::ParameterShapePlan;
use kamerton_contracts::v1::{FreezeLeafDecodeError, decode_freeze_ordinals};
use kamerton_host_optimizer::OptimizerFreezeSelection;

/// Admits the exact canonical request-local freeze leaf through the shared cohort layout owner.
pub fn admit(
    bytes: &[u8],
    plan: &ParameterShapePlan,
) -> Result<OptimizerFreezeSelection, OperationFailure> {
    let ordinals = decode_freeze_ordinals(bytes).map_err(|error| match error {
        FreezeLeafDecodeError::Encoding => {
            OperationFailure::io("freeze selection must have exact canonical JSON bytes")
        }
        FreezeLeafDecodeError::Selection => OperationFailure::usage(
            "freeze selection fields differ from one array of canonical decimal-string ordinals",
        ),
    })?;
    OptimizerFreezeSelection::new(plan, &ordinals).map_err(OperationFailure::usage)
}
