//! Exact backend-free OPT-AGE-001 cohort slices for rust_burn optimizer parameters.

use kamerton_configuration::{GraphParameterRole, ModelConfiguration, ParameterShapeDescriptor};

use super::OptimizerStepError;

/// Closed broadcast direction for one contiguous OPT-AGE-001 cohort-product slice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OptimizerCohortBroadcast {
    /// The parameter is rank one and consumes the slice directly.
    Vector,
    /// Each matrix row consumes one product.
    Rows,
    /// Each matrix column consumes one product.
    Columns,
}

/// One exact contiguous cohort-product slice and parameter broadcast direction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct OptimizerCohortSlice {
    start: usize,
    count: usize,
    broadcast: OptimizerCohortBroadcast,
}

impl OptimizerCohortSlice {
    pub(crate) const fn start(self) -> usize {
        self.start
    }

    pub(crate) const fn count(self) -> usize {
        self.count
    }

    pub(crate) const fn broadcast(self) -> OptimizerCohortBroadcast {
        self.broadcast
    }
}

pub(crate) fn cohort_slice(
    model: &ModelConfiguration,
    descriptor: &ParameterShapeDescriptor,
) -> Result<OptimizerCohortSlice, OptimizerStepError> {
    let model_width = dimension(model.model_width())?;
    let intermediate_width = dimension(model.intermediate_width())?;
    let block_count = dimension(model.block_count())?;
    let output_width = dimension(model.output_width())?;
    let per_block = checked_add(model_width, intermediate_width)?;
    let blocks_end = checked_add(model_width, checked_mul(block_count, per_block)?)?;
    let output_base = checked_add(model_width, blocks_end)?;
    let block_base = descriptor
        .block_ordinal()
        .map(|block| {
            if block >= block_count {
                return Err(OptimizerStepError::InventoryMismatch);
            }
            checked_add(model_width, checked_mul(block, per_block)?)
        })
        .transpose()?
        .unwrap_or(0);
    let (start, count, broadcast) = match descriptor.graph_role() {
        GraphParameterRole::InputProjectionWeight => {
            (0, model_width, OptimizerCohortBroadcast::Rows)
        }
        GraphParameterRole::BlockNormalizationScale => {
            (block_base, model_width, OptimizerCohortBroadcast::Vector)
        }
        GraphParameterRole::BlockUpProjectionWeight
        | GraphParameterRole::BlockGateProjectionWeight => (
            checked_add(block_base, model_width)?,
            intermediate_width,
            OptimizerCohortBroadcast::Rows,
        ),
        GraphParameterRole::BlockDownProjectionWeight => (
            checked_add(block_base, model_width)?,
            intermediate_width,
            OptimizerCohortBroadcast::Columns,
        ),
        GraphParameterRole::FinalNormalizationScale => {
            (blocks_end, model_width, OptimizerCohortBroadcast::Vector)
        }
        GraphParameterRole::OutputProjectionWeight => {
            (output_base, output_width, OptimizerCohortBroadcast::Rows)
        }
        GraphParameterRole::OutputProjectionBias => {
            (output_base, output_width, OptimizerCohortBroadcast::Vector)
        }
    };
    Ok(OptimizerCohortSlice {
        start: usize::try_from(start)
            .map_err(|_error| OptimizerStepError::ExtentUnrepresentable)?,
        count: usize::try_from(count)
            .map_err(|_error| OptimizerStepError::ExtentUnrepresentable)?,
        broadcast,
    })
}

fn dimension(value: i32) -> Result<u64, OptimizerStepError> {
    u64::try_from(value).map_err(|_error| OptimizerStepError::ExtentUnrepresentable)
}

fn checked_add(left: u64, right: u64) -> Result<u64, OptimizerStepError> {
    left.checked_add(right)
        .ok_or(OptimizerStepError::ExtentUnrepresentable)
}

fn checked_mul(left: u64, right: u64) -> Result<u64, OptimizerStepError> {
    left.checked_mul(right)
        .ok_or(OptimizerStepError::ExtentUnrepresentable)
}
