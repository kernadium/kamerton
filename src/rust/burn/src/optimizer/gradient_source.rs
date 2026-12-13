//! Private optimizer view over resident rust_burn gradient authority.

use core::fmt;

use kamerton_contracts::v1::TensorShape;

/// One resident fp32 gradient name and shape, without a host payload.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct OptimizerGradientDescriptor {
    canonical_name: String,
    shape: TensorShape,
}

impl OptimizerGradientDescriptor {
    pub(crate) const fn new(canonical_name: String, shape: TensorShape) -> Self {
        Self {
            canonical_name,
            shape,
        }
    }

    pub(crate) fn canonical_name(&self) -> &str {
        &self.canonical_name
    }

    pub(crate) const fn shape(&self) -> &TensorShape {
        &self.shape
    }
}

/// One refusal while observing a resident gradient registry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum OptimizerGradientSourceError {
    IndexOutOfRange,
    AllocationFailed,
}

impl fmt::Display for OptimizerGradientSourceError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IndexOutOfRange => formatter.write_str("gradient source index is out of range"),
            Self::AllocationFailed => {
                formatter.write_str("gradient source metadata allocation failed")
            }
        }
    }
}

impl std::error::Error for OptimizerGradientSourceError {}

/// Optimizer metadata view over one complete resident reverse transaction.
///
/// The exact configuration and caller-authenticated input-plus-target batch identity are part of
/// gradient authority. No method materializes a gradient payload; a future resident apply adapter
/// must consume the corresponding private tensors directly and use only its declared scalar
/// status/public inspection boundaries.
pub(crate) trait OptimizerGradientSource {
    fn configuration_sha256(&self) -> &str;

    fn batch_identity(&self) -> &str;

    fn source_parameter_generation_id(&self) -> &str;

    fn gradient_count(&self) -> u64;

    fn descriptor(
        &self,
        index: u64,
    ) -> Result<OptimizerGradientDescriptor, OptimizerGradientSourceError>;
}
