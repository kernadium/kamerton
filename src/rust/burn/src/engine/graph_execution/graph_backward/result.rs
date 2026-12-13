//! Atomic public result types for rust_burn's complete resident graph reverse.

use burn::tensor::{Bool, DType, Tensor};
use kamerton_contracts::v1::{ElementDataType, TensorShape};

use super::super::BurnParameterGenerationId;
use super::super::graph_forward::retained::RankedTensor;

/// One immutable fp32 parameter gradient with its canonical GRAPH-001 identity.
#[derive(Debug)]
pub struct BurnGradientRegistryEntry {
    pub(super) canonical_name: String,
    pub(super) shape: TensorShape,
    pub(super) values: Box<[f32]>,
    pub(crate) tensor: RankedTensor,
}

impl BurnGradientRegistryEntry {
    /// Returns the exact canonical parameter name.
    #[must_use]
    pub fn canonical_name(&self) -> &str {
        &self.canonical_name
    }

    /// Returns the immutable canonical gradient shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Returns synchronized finite fp32 values in canonical row-major order.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        debug_assert_eq!(self.tensor.data_type(), DType::F32);
        &self.values
    }

    #[cfg(test)]
    pub(in crate::engine) const fn tensor(&self) -> &RankedTensor {
        &self.tensor
    }
}

/// One complete canonical gradient generation bound to its exact parameter generation.
#[derive(Debug)]
pub struct BurnGradientRegistry {
    pub(super) entries: Box<[BurnGradientRegistryEntry]>,
    pub(super) configuration_sha256: String,
    pub(super) batch_identity: String,
    pub(super) source_parameter_generation_id: BurnParameterGenerationId,
    pub(super) loss_finite: Option<Tensor<1, Bool>>,
}

impl BurnGradientRegistry {
    /// Returns all gradients in canonical parameter order.
    #[must_use]
    pub fn entries(&self) -> &[BurnGradientRegistryEntry] {
        &self.entries
    }

    /// Returns the complete gradient count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether this complete registry contains no gradients.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns one gradient by exact canonical parameter name.
    #[must_use]
    pub fn get(&self, canonical_name: &str) -> Option<&BurnGradientRegistryEntry> {
        self.entries
            .iter()
            .find(|entry| entry.canonical_name == canonical_name)
    }

    /// Returns the exact configuration identity authenticated for this reverse transaction.
    #[must_use]
    pub fn configuration_sha256(&self) -> &str {
        &self.configuration_sha256
    }

    /// Returns the caller-authenticated input-plus-target batch identity.
    #[must_use]
    pub fn batch_identity(&self) -> &str {
        &self.batch_identity
    }

    /// Returns the exact source parameter-generation identity.
    #[must_use]
    pub const fn source_parameter_generation_id(&self) -> &BurnParameterGenerationId {
        &self.source_parameter_generation_id
    }
}

/// One complete scalar loss, input gradient, and canonical parameter-gradient generation.
#[derive(Debug)]
pub struct BurnGraphBackwardResult {
    pub(super) loss: f32,
    pub(super) input_shape: TensorShape,
    pub(super) input_values: Box<[f32]>,
    pub(in crate::engine) input_tensor: Tensor<2>,
    pub(super) gradient_registry: BurnGradientRegistry,
    pub(in crate::engine) source_forward_publication:
        Option<std::sync::Weak<super::super::graph_forward::result::PublishedForwardResult>>,
}

impl BurnGraphBackwardResult {
    pub(crate) fn matches_forward(&self, forward: &super::super::BurnGraphForwardResult) -> bool {
        self.source_forward_publication
            .as_ref()
            .is_some_and(|source| {
                std::sync::Weak::ptr_eq(source, &std::sync::Arc::downgrade(&forward.publication))
            })
    }

    /// Returns the finite rank-zero fp32 configured loss.
    #[must_use]
    pub const fn loss(&self) -> f32 {
        self.loss
    }

    /// Returns the exact fresh `[batch,input_width]` input-gradient shape.
    #[must_use]
    pub const fn input_gradient_shape(&self) -> &TensorShape {
        &self.input_shape
    }

    /// Returns synchronized bfloat16 input-gradient values in canonical row-major order.
    #[must_use]
    pub fn input_gradient_values(&self) -> &[f32] {
        debug_assert!(matches!(
            self.input_tensor.dtype(),
            DType::BF16 | DType::F32
        ));
        &self.input_values
    }

    /// Returns every synchronized fp32 parameter gradient in canonical parameter order.
    #[must_use]
    pub const fn gradient_registry(&self) -> &BurnGradientRegistry {
        &self.gradient_registry
    }

    /// Returns the input-gradient storage dtype.
    #[must_use]
    pub fn activation_data_type(&self) -> ElementDataType {
        if self.input_tensor.dtype() == DType::BF16 {
            ElementDataType::BFloat16
        } else {
            ElementDataType::Binary32
        }
    }

    /// Returns the parameter-gradient storage dtype.
    #[must_use]
    pub const fn parameter_gradient_data_type(&self) -> ElementDataType {
        ElementDataType::Binary32
    }

    #[cfg(test)]
    pub(in crate::engine) const fn input_gradient_tensor(&self) -> &Tensor<2> {
        &self.input_tensor
    }
}
