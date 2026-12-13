//! Exact configuration-derived resource budget for one state TensorPack member.

use kamerton_tensorpack::{TensorPackResourceBudget, exact_tensorpack_resource_budget};

use crate::configuration::{OptimizerVariant, ParameterShapePlan};

use super::OptimizerStateCodecError;
use super::state_layout::physical_layout;

/// Derives the exact shape-budgeted TensorPack bounds for one complete state carrier.
///
/// # Errors
///
/// Returns [`OptimizerStateCodecError::ResourceBudgetOverflow`] on arithmetic overflow.
pub fn state_resource_budget(
    plan: &ParameterShapePlan,
    variant: OptimizerVariant,
) -> Result<TensorPackResourceBudget, OptimizerStateCodecError> {
    let layout = physical_layout(plan, variant)?;
    exact_tensorpack_resource_budget(
        layout
            .iter()
            .map(|entry| (entry.name(), entry.data_type(), entry.dimensions())),
    )
    .ok_or(OptimizerStateCodecError::ResourceBudgetOverflow)
}
