//! Consumer-owned observation port over one immutable resident gradient generation.

use core::fmt;

use kamerton_contracts::v1::TensorShape;

/// One provider-observed gradient name and shape.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct OptimizerGradientDescriptor {
    canonical_name: String,
    shape: TensorShape,
}

impl OptimizerGradientDescriptor {
    /// Owns one already-validated provider observation.
    #[must_use]
    pub(crate) fn new(canonical_name: String, shape: TensorShape) -> Self {
        Self {
            canonical_name,
            shape,
        }
    }

    /// Returns the canonical parameter name owning this gradient.
    #[must_use]
    pub(crate) fn canonical_name(&self) -> &str {
        &self.canonical_name
    }

    /// Returns the exact logical gradient shape.
    #[must_use]
    pub(crate) const fn shape(&self) -> &TensorShape {
        &self.shape
    }
}

/// A gradient source could not provide one immutable observation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OptimizerGradientSourceError;

impl fmt::Display for OptimizerGradientSourceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("optimizer gradient observation is unavailable")
    }
}

impl std::error::Error for OptimizerGradientSourceError {}

/// Backend-neutral inventory observations over one immutable gradient generation.
pub(crate) trait OptimizerGradientSource {
    /// Observes the complete gradient count.
    fn gradient_count(&self) -> Result<u64, OptimizerGradientSourceError>;

    /// Observes the parameter generation from which these gradients were computed.
    fn source_parameter_generation_id(&self) -> Result<String, OptimizerGradientSourceError>;

    /// Observes one descriptor in canonical parameter order.
    fn descriptor(
        &self,
        index: u64,
    ) -> Result<OptimizerGradientDescriptor, OptimizerGradientSourceError>;
}
