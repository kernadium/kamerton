//! Existing native initialization adapter over the real engine parameter registry.

use kamerton_host_optimizer::{
    OptimizerParameterDescriptor, OptimizerParameterSource, ParameterSourceError,
};
use kamerton_host_parameters::ParameterRegistry;

/// Immutable consumer-port borrow of one canonical host parameter generation.
pub struct RegistryParameterSource<'registry> {
    registry: &'registry ParameterRegistry,
}

impl<'registry> RegistryParameterSource<'registry> {
    /// Binds the complete immutable registry without copying parameter values.
    pub const fn new(registry: &'registry ParameterRegistry) -> Self {
        Self { registry }
    }
}

impl OptimizerParameterSource for RegistryParameterSource<'_> {
    fn parameter_count(&self) -> Result<u64, ParameterSourceError> {
        u64::try_from(self.registry.len()).map_err(|_| ParameterSourceError::Unavailable)
    }

    fn parameter_generation_id(&self) -> Result<String, ParameterSourceError> {
        Ok(self.registry.generation_id().to_owned())
    }

    fn descriptor(&self, index: u64) -> Result<OptimizerParameterDescriptor, ParameterSourceError> {
        let index = usize::try_from(index).map_err(|_| ParameterSourceError::Unavailable)?;
        let entry = self
            .registry
            .entries()
            .get(index)
            .ok_or(ParameterSourceError::Unavailable)?;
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
        let parameter_index =
            usize::try_from(parameter_index).map_err(|_| ParameterSourceError::Unavailable)?;
        let start =
            usize::try_from(element_offset).map_err(|_| ParameterSourceError::Unavailable)?;
        let end = start
            .checked_add(destination.len())
            .ok_or(ParameterSourceError::Unavailable)?;
        let source = self
            .registry
            .entries()
            .get(parameter_index)
            .and_then(|entry| entry.values().get(start..end))
            .ok_or(ParameterSourceError::Unavailable)?;
        destination.copy_from_slice(source);
        Ok(())
    }
}
