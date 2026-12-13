//! Shared runner-owned authenticated gradient transport for family consumers; no gradient math.

use crate::configuration::ParameterShapePlan;
use crate::operation_error::{OperationFailure, OperationFailureClass};
use kamerton_contracts::v1::ElementDataType;
use kamerton_cryptography::sha256_hex;
use kamerton_host_optimizer::{
    OptimizerGradientDescriptor, OptimizerGradientSource, OptimizerGradientSourceError,
};
use kamerton_tensorpack::{TensorPackResourceBudget, decode_tensorpack};

/// Owned, authenticated fp32 gradient snapshot in canonical parameter role order.
pub struct SnapshotGradients {
    plan: ParameterShapePlan,
    generation: String,
    values: Vec<Vec<f32>>,
}

impl SnapshotGradients {
    /// Authenticates the complete role, shape, dtype and finite input inventory once.
    /// # Errors
    /// Refuses malformed TensorPack input, foreign roles/extents or nonfinite gradients.
    pub fn admit(
        plan: ParameterShapePlan,
        generation: String,
        bytes: &[u8],
    ) -> Result<Self, OperationFailure> {
        let count = u32::try_from(plan.parameter_count()).map_err(OperationFailure::usage)?;
        let records = decode_tensorpack(
            bytes,
            &sha256_hex(bytes),
            TensorPackResourceBudget::new(bytes.len() as u64, count, bytes.len() as u64),
        )
        .map_err(OperationFailure::io)?;
        if records.len() as u64 != plan.parameter_count() {
            return Err(OperationFailure::usage(
                "gradient snapshot inventory differs",
            ));
        }
        let mut values = Vec::new();
        for ordinal in 0..plan.parameter_count() {
            let descriptor = plan.descriptor(ordinal).map_err(OperationFailure::usage)?;
            let record = records
                .iter()
                .find(|record| record.name().as_str() == descriptor.canonical_name())
                .ok_or_else(|| OperationFailure::usage("gradient name absent"))?;
            if record.data_type() != ElementDataType::Binary32
                || record.dimensions() != descriptor.shape().dimensions()
            {
                return Err(OperationFailure::usage("gradient dtype or shape differs"));
            }
            // Contract: TENSORPACK-001 stores each FP32 gradient in four little-endian bytes.
            let values_row = record
                .payload()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect::<Vec<_>>();
            if values_row.iter().any(|value| !value.is_finite()) {
                return Err(OperationFailure {
                    class: OperationFailureClass::NonFinite,
                    message: "gradient snapshot contains nonfinite values".into(),
                });
            }
            values.push(values_row);
        }
        Ok(Self {
            plan,
            generation,
            values,
        })
    }
}

/// Immutable gradient consumer view; owns no engine code or tensor copies.
pub struct GradientSource<'source> {
    /// Checked model parameter role inventory.
    pub plan: &'source ParameterShapePlan,
    /// Current authenticated parameter generation.
    pub generation: &'source str,
    /// Actual binary32 parameter gradients in role order.
    pub values: &'source [Vec<f32>],
}

impl SnapshotGradients {
    /// Borrows the already-authenticated gradient transport without copying tensors.
    #[must_use]
    pub fn source(&self) -> GradientSource<'_> {
        GradientSource {
            plan: &self.plan,
            generation: &self.generation,
            values: &self.values,
        }
    }
}

impl OptimizerGradientSource for GradientSource<'_> {
    fn gradient_count(&self) -> Result<u64, OptimizerGradientSourceError> {
        Ok(self.plan.parameter_count())
    }

    fn source_parameter_generation_id(&self) -> Result<String, OptimizerGradientSourceError> {
        Ok(self.generation.to_owned())
    }

    fn descriptor(
        &self,
        index: u64,
    ) -> Result<OptimizerGradientDescriptor, OptimizerGradientSourceError> {
        let descriptor = self
            .plan
            .descriptor(index)
            .map_err(|_| OptimizerGradientSourceError)?;
        Ok(OptimizerGradientDescriptor::new(
            descriptor.canonical_name().to_owned(),
            descriptor.shape().clone(),
        ))
    }

    fn copy_gradient_block(
        &self,
        gradient_index: u64,
        element_offset: u64,
        destination: &mut [f32],
    ) -> Result<(), OptimizerGradientSourceError> {
        let index = usize::try_from(gradient_index).map_err(|_| OptimizerGradientSourceError)?;
        let values = self.values.get(index).map(Vec::as_slice);
        copy_gradient_slice(values, element_offset, destination)
    }
}

/// Copies one bounded gradient slice from `values` at `offset` into `dst`.
/// # Errors
/// Returns [`OptimizerGradientSourceError`] on out-of-bounds index or range.
pub fn copy_gradient_slice(
    values: Option<&[f32]>,
    offset: u64,
    dst: &mut [f32],
) -> Result<(), OptimizerGradientSourceError> {
    let start = usize::try_from(offset).ok();
    let end = start.and_then(|begin| begin.checked_add(dst.len()));
    let src = values
        .zip(start.zip(end))
        .and_then(|(row, (lo, hi))| row.get(lo..hi));
    dst.copy_from_slice(src.ok_or(OptimizerGradientSourceError)?);
    Ok(())
}
