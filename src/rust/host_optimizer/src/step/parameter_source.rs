//! Consumer-owned bounded read port over one immutable parameter generation.

use kamerton_contracts::v1::TensorShape;

use super::ParameterSourceError;

/// One provider-observed parameter name and shape without optimizer policy metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptimizerParameterDescriptor {
    canonical_name: String,
    shape: TensorShape,
}

impl OptimizerParameterDescriptor {
    /// Owns one source-observed canonical name and checked shape.
    #[must_use]
    pub const fn new(canonical_name: String, shape: TensorShape) -> Self {
        Self {
            canonical_name,
            shape,
        }
    }

    /// Returns the source-observed canonical parameter name.
    #[must_use]
    pub fn canonical_name(&self) -> &str {
        &self.canonical_name
    }

    /// Returns the source-observed checked tensor shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }
}

/// Bounded optimizer-owned observations over one immutable binary32 parameter generation.
pub trait OptimizerParameterSource {
    /// Observes the complete number of parameters.
    ///
    /// # Errors
    ///
    /// Returns [`ParameterSourceError`] when the count cannot be observed.
    fn parameter_count(&self) -> Result<u64, ParameterSourceError>;

    /// Observes the lowercase SHA-256 identity of the complete generation.
    ///
    /// # Errors
    ///
    /// Returns [`ParameterSourceError`] when the identity cannot be observed.
    fn parameter_generation_id(&self) -> Result<String, ParameterSourceError>;

    /// Observes one parameter descriptor in provider order.
    ///
    /// # Errors
    ///
    /// Returns [`ParameterSourceError`] when the indexed descriptor cannot be observed.
    fn descriptor(&self, index: u64) -> Result<OptimizerParameterDescriptor, ParameterSourceError>;

    /// Copies one complete requested block beginning at a row-major element offset.
    ///
    /// # Errors
    ///
    /// Returns [`ParameterSourceError`] when the complete block cannot be copied.
    fn copy_parameter_block(
        &self,
        parameter_index: u64,
        element_offset: u64,
        destination: &mut [f32],
    ) -> Result<(), ParameterSourceError>;
}
