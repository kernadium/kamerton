//! Typed public boundary for the resident first-block projection training segment.

use burn::tensor::bf16;
use kamerton_contracts::v1::{ElementDataType, TensorShape};

use super::super::BurnParameterGenerationId;

/// Fresh outputs from one resident bfloat16 dual-projection forward/backward phase.
#[derive(Clone, Debug, PartialEq)]
pub struct BurnProjectionTrainingResult {
    pub(super) projection_shape: TensorShape,
    pub(super) parameter_generation_id: BurnParameterGenerationId,
    pub(super) up_projection: Vec<bf16>,
    pub(super) gate_projection: Vec<bf16>,
    pub(super) residual_stream_gradient: Vec<bf16>,
    pub(super) normalization_scale_gradient: Vec<f32>,
    pub(super) up_projection_weight_gradient: Vec<f32>,
    pub(super) gate_projection_weight_gradient: Vec<f32>,
    pub(super) fusion_enabled: bool,
}

impl BurnProjectionTrainingResult {
    /// Returns the fresh `[batch,intermediate_width]` projection result shape.
    #[must_use]
    pub const fn projection_shape(&self) -> &TensorShape {
        &self.projection_shape
    }

    /// Returns the exact parameter generation consumed by the segment.
    #[must_use]
    pub const fn parameter_generation_id(&self) -> &BurnParameterGenerationId {
        &self.parameter_generation_id
    }

    /// Returns the stored bfloat16 up-projection values in row-major order.
    #[must_use]
    pub fn up_projection(&self) -> &[bf16] {
        &self.up_projection
    }

    /// Returns the stored bfloat16 gate-projection values in row-major order.
    #[must_use]
    pub fn gate_projection(&self) -> &[bf16] {
        &self.gate_projection
    }

    /// Returns the stored bfloat16 residual-stream gradient in row-major order.
    #[must_use]
    pub fn residual_stream_gradient(&self) -> &[bf16] {
        &self.residual_stream_gradient
    }

    /// Returns the fp32 first-block normalization-scale gradient.
    #[must_use]
    pub fn normalization_scale_gradient(&self) -> &[f32] {
        &self.normalization_scale_gradient
    }

    /// Returns the fp32 up-projection master-weight gradient in `[intermediate,model]` order.
    #[must_use]
    pub fn up_projection_weight_gradient(&self) -> &[f32] {
        &self.up_projection_weight_gradient
    }

    /// Returns the fp32 gate-projection master-weight gradient in `[intermediate,model]` order.
    #[must_use]
    pub fn gate_projection_weight_gradient(&self) -> &[f32] {
        &self.gate_projection_weight_gradient
    }

    /// Returns whether Burn fusion was compiled into the executed ROCm backend arm.
    #[must_use]
    pub const fn fusion_enabled(&self) -> bool {
        self.fusion_enabled
    }

    /// Returns the activation and activation-gradient storage dtype.
    #[must_use]
    pub const fn activation_data_type(&self) -> ElementDataType {
        ElementDataType::BFloat16
    }

    /// Returns the master-parameter and parameter-gradient storage dtype.
    #[must_use]
    pub const fn parameter_data_type(&self) -> ElementDataType {
        ElementDataType::Binary32
    }
}
