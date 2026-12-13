//! Complete binary32 parameter gradients in canonical parameter order.

use std::collections::BTreeMap;

use crate::data_type::Tensor;
use crate::kernels::OperatorError;

use super::ParameterRegistry;

/// One immutable parameter gradient and its exact canonical parameter name.
#[derive(Debug)]
pub struct GradientRegistryEntry {
    canonical_name: String,
    tensor: Tensor<f32>,
}

impl GradientRegistryEntry {
    /// Returns the exact canonical parameter name.
    #[must_use]
    pub fn canonical_name(&self) -> &str {
        &self.canonical_name
    }

    /// Returns the binary32 parameter gradient.
    #[must_use]
    pub const fn tensor(&self) -> &Tensor<f32> {
        &self.tensor
    }
}

/// One complete gradient generation bound to its source parameter generation.
#[derive(Debug)]
pub struct GradientRegistry {
    entries: Box<[GradientRegistryEntry]>,
    source_parameter_generation_id: String,
}

impl GradientRegistry {
    pub(super) fn from_named(
        parameters: &ParameterRegistry,
        mut gradients: BTreeMap<String, Tensor<f32>>,
    ) -> Result<Self, OperatorError> {
        if gradients.len() != parameters.len() {
            return Err(OperatorError::DimensionMismatch);
        }
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(parameters.len())
            .map_err(|_| OperatorError::ExtentOverflow)?;
        for parameter in parameters.entries() {
            let Some(tensor) = gradients.remove(parameter.canonical_name()) else {
                return Err(OperatorError::DimensionMismatch);
            };
            if tensor.shape() != parameter.shape() {
                return Err(OperatorError::DimensionMismatch);
            }
            entries.push(GradientRegistryEntry {
                canonical_name: parameter.canonical_name().to_owned(),
                tensor,
            });
        }
        if !gradients.is_empty() {
            return Err(OperatorError::DimensionMismatch);
        }
        Ok(Self {
            entries: entries.into_boxed_slice(),
            source_parameter_generation_id: parameters.generation_id().to_owned(),
        })
    }

    /// Returns all gradients in canonical parameter order.
    #[must_use]
    pub fn entries(&self) -> &[GradientRegistryEntry] {
        &self.entries
    }

    /// Returns the complete gradient count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether this complete registry has no gradients.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns one gradient by exact canonical parameter name.
    #[must_use]
    pub fn get(&self, canonical_name: &str) -> Option<&GradientRegistryEntry> {
        self.entries
            .iter()
            .find(|entry| entry.canonical_name == canonical_name)
    }

    /// Returns the exact source parameter-generation identity.
    #[must_use]
    pub fn source_parameter_generation_id(&self) -> &str {
        &self.source_parameter_generation_id
    }
}
