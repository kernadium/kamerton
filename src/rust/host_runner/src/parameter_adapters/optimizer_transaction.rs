//! Private runner staging through the optimizer's consumer-owned parameter ports.

use crate::configuration::ParameterShapePlan;
use kamerton_host_optimizer::{
    OptimizerParameterDescriptor, OptimizerParameterSource, OptimizerParameterUpdateError,
    OptimizerParameterUpdateTransaction, OptimizerStepError, ParameterSourceError,
};
use kamerton_host_parameters::ParameterRegistry;

/// Private host staging that publishes only a complete optimizer parameter candidate.
pub struct NativeParameterTransaction {
    source_generation: String,
    completed: OwnedParameterSource,
}

struct OwnedParameterSource {
    plan: ParameterShapePlan,
    generation: String,
    values: Vec<Vec<f32>>,
}

impl NativeParameterTransaction {
    /// Copies one immutable source into private staging under its next authenticated generation.
    ///
    /// # Errors
    /// Refuses an unrepresentable extent or failed complete allocation.
    pub fn new(
        plan: ParameterShapePlan,
        source: &ParameterRegistry,
        generation: String,
    ) -> Result<Self, OptimizerStepError> {
        let mut values = Vec::new();
        values
            .try_reserve_exact(source.len())
            .map_err(|_| OptimizerStepError::AllocationFailed)?;
        for entry in source.entries() {
            let mut copied = Vec::new();
            copied
                .try_reserve_exact(entry.values().len())
                .map_err(|_| OptimizerStepError::AllocationFailed)?;
            copied.extend_from_slice(entry.values());
            values.push(copied);
        }
        Ok(Self {
            source_generation: source.generation_id().to_owned(),
            completed: OwnedParameterSource {
                plan,
                generation,
                values,
            },
        })
    }
}

impl OptimizerParameterUpdateTransaction for NativeParameterTransaction {
    fn source_parameter_generation_id(&self) -> &str {
        &self.source_generation
    }

    fn write_parameter_block(
        &mut self,
        parameter_index: u64,
        element_offset: u64,
        values: &[f32],
    ) -> Result<(), OptimizerParameterUpdateError> {
        let index = usize::try_from(parameter_index).map_err(|_| OptimizerParameterUpdateError)?;
        let start = usize::try_from(element_offset).map_err(|_| OptimizerParameterUpdateError)?;
        let end = start
            .checked_add(values.len())
            .ok_or(OptimizerParameterUpdateError)?;
        let destination = self
            .completed
            .values
            .get_mut(index)
            .and_then(|entry| entry.get_mut(start..end))
            .ok_or(OptimizerParameterUpdateError)?;
        destination.copy_from_slice(values);
        Ok(())
    }

    fn complete(
        self: Box<Self>,
    ) -> Result<Box<dyn OptimizerParameterSource>, OptimizerParameterUpdateError> {
        Ok(Box::new(self.completed))
    }
}

impl OptimizerParameterSource for OwnedParameterSource {
    fn parameter_count(&self) -> Result<u64, ParameterSourceError> {
        Ok(self.plan.parameter_count())
    }

    fn parameter_generation_id(&self) -> Result<String, ParameterSourceError> {
        Ok(self.generation.clone())
    }

    fn descriptor(&self, index: u64) -> Result<OptimizerParameterDescriptor, ParameterSourceError> {
        let entry = self
            .plan
            .descriptor(index)
            .map_err(|_| ParameterSourceError::Unavailable)?;
        Ok(OptimizerParameterDescriptor::new(
            entry.canonical_name().to_owned(),
            entry.shape().clone(),
        ))
    }

    fn copy_parameter_block(
        &self,
        parameter_index: u64,
        element_offset: u64,
        destination: &mut [f32],
    ) -> Result<(), ParameterSourceError> {
        let index =
            usize::try_from(parameter_index).map_err(|_| ParameterSourceError::Unavailable)?;
        let start =
            usize::try_from(element_offset).map_err(|_| ParameterSourceError::Unavailable)?;
        let end = start
            .checked_add(destination.len())
            .ok_or(ParameterSourceError::Unavailable)?;
        let source = self
            .values
            .get(index)
            .and_then(|entry| entry.get(start..end))
            .ok_or(ParameterSourceError::Unavailable)?;
        destination.copy_from_slice(source);
        Ok(())
    }
}

/// Captures complete parameter values through the optimizer-owned bounded port.
///
/// # Errors
/// Refuses a plan, extent, allocation, or source observation failure.
pub fn completed_values(
    plan: &ParameterShapePlan,
    source: &dyn OptimizerParameterSource,
) -> Result<Vec<Vec<f32>>, OptimizerStepError> {
    let count = usize::try_from(plan.parameter_count())
        .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    for ordinal in 0..plan.parameter_count() {
        let extent = usize::try_from(plan.descriptor(ordinal)?.shape().element_count())
            .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
        let mut copied = Vec::new();
        copied
            .try_reserve_exact(extent)
            .map_err(|_| OptimizerStepError::AllocationFailed)?;
        copied.resize(extent, f32::NAN);
        source.copy_parameter_block(ordinal, 0, &mut copied)?;
        values.push(copied);
    }
    Ok(values)
}
