//! Adapt the engine-owned immutable registry to the optimizer consumer's metadata interface.

use crate::engine::{BurnGradientSourceError, BurnResidentGradientSource};
use crate::optimizer::{
    OptimizerGradientDescriptor, OptimizerGradientSource, OptimizerGradientSourceError,
};

#[cfg(test)]
mod when_engine_gradient_metadata_is_adapted_tests;

impl<Source: BurnResidentGradientSource + ?Sized> OptimizerGradientSource for Source {
    fn configuration_sha256(&self) -> &str {
        self.source_configuration_sha256()
    }

    fn batch_identity(&self) -> &str {
        self.source_batch_identity()
    }

    fn source_parameter_generation_id(&self) -> &str {
        self.source_generation_sha256()
    }

    fn gradient_count(&self) -> u64 {
        self.resident_gradient_count()
    }

    fn descriptor(
        &self,
        index: u64,
    ) -> Result<OptimizerGradientDescriptor, OptimizerGradientSourceError> {
        let (name, shape) = self
            .resident_descriptor(index)
            .map_err(|error| match error {
                BurnGradientSourceError::IndexOutOfRange => {
                    OptimizerGradientSourceError::IndexOutOfRange
                }
                BurnGradientSourceError::AllocationFailed => {
                    OptimizerGradientSourceError::AllocationFailed
                }
            })?;
        Ok(OptimizerGradientDescriptor::new(name, shape))
    }
}
