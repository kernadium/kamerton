//! Immutable native reverse results and their owning master-generation provenance.

use super::LogicalTensor;
use kamerton_configuration::ParameterShapePlan;

/// Complete canonical binary32 parameter gradients produced only by this engine's backward.
pub struct Gradients {
    pub(crate) configuration_sha256: String,
    pub(crate) input: super::content_identity::ContentIdentity,
    pub(crate) target: super::content_identity::ContentIdentity,
    pub(crate) plan: ParameterShapePlan,
    pub(crate) generation: String,
    pub(crate) batch_identity: String,
    pub(crate) values: Vec<Vec<f32>>,
}

impl Gradients {
    /// Returns the master generation from which the complete gradients were computed.
    #[must_use]
    pub fn generation(&self) -> &str {
        &self.generation
    }

    /// Returns the authenticated ordered batch identity owning the backward invocation.
    #[must_use]
    pub fn batch_identity(&self) -> &str {
        &self.batch_identity
    }

    /// Borrows one canonical fp32 parameter gradient without changing its storage.
    #[must_use]
    pub fn values(&self, parameter_index: usize) -> Option<&[f32]> {
        self.values.get(parameter_index).map(Vec::as_slice)
    }
}

/// Complete immutable backward result, before any parameter or optimizer adoption.
pub struct BackwardResult {
    pub(crate) loss: f32,
    pub(crate) input_gradient: LogicalTensor,
    pub(crate) gradients: Gradients,
}

impl BackwardResult {
    /// Returns the final binary32 mean loss.
    #[must_use]
    pub const fn loss(&self) -> f32 {
        self.loss
    }

    /// Borrows the input gradient in its actual compute representation.
    #[must_use]
    pub const fn input_gradient(&self) -> &LogicalTensor {
        &self.input_gradient
    }

    /// Borrows complete immutable binary32 master-parameter gradients.
    #[must_use]
    pub const fn gradients(&self) -> &Gradients {
        &self.gradients
    }
}
