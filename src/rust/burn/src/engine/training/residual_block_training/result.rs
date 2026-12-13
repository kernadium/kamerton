//! Typed boundary for rust_burn's resident first residual-block training segment.

use burn::tensor::bf16;
use kamerton_contracts::v1::{ElementDataType, TensorShape};

use super::super::BurnParameterGenerationId;

/// Fresh outputs from one resident bfloat16 residual-block forward/backward phase.
#[derive(Clone, Debug, PartialEq)]
pub struct BurnResidualBlockTrainingResult {
    pub(super) residual_shape: TensorShape,
    pub(super) parameter_generation_id: BurnParameterGenerationId,
    pub(super) next_residual_stream: Vec<bf16>,
    pub(super) residual_stream_gradient: Vec<bf16>,
    pub(super) normalization_scale_gradient: Vec<f32>,
    pub(super) up_projection_weight_gradient: Vec<f32>,
    pub(super) gate_projection_weight_gradient: Vec<f32>,
    pub(super) down_projection_weight_gradient: Vec<f32>,
    pub(super) fusion_enabled: bool,
}

impl BurnResidualBlockTrainingResult {
    /// Returns the fresh `[batch,model_width]` residual result shape.
    #[must_use]
    pub const fn residual_shape(&self) -> &TensorShape {
        &self.residual_shape
    }

    /// Returns the exact parameter generation consumed by the segment.
    #[must_use]
    pub const fn parameter_generation_id(&self) -> &BurnParameterGenerationId {
        &self.parameter_generation_id
    }

    /// Returns the stored bfloat16 next residual stream in row-major order.
    #[must_use]
    pub fn next_residual_stream(&self) -> &[bf16] {
        &self.next_residual_stream
    }

    /// Returns the stored bfloat16 gradient for the block input.
    #[must_use]
    pub fn residual_stream_gradient(&self) -> &[bf16] {
        &self.residual_stream_gradient
    }

    /// Returns the fp32 first-block normalization-scale gradient.
    #[must_use]
    pub fn normalization_scale_gradient(&self) -> &[f32] {
        &self.normalization_scale_gradient
    }

    /// Returns the fp32 up-projection master-weight gradient.
    #[must_use]
    pub fn up_projection_weight_gradient(&self) -> &[f32] {
        &self.up_projection_weight_gradient
    }

    /// Returns the fp32 gate-projection master-weight gradient.
    #[must_use]
    pub fn gate_projection_weight_gradient(&self) -> &[f32] {
        &self.gate_projection_weight_gradient
    }

    /// Returns the fp32 down-projection master-weight gradient.
    #[must_use]
    pub fn down_projection_weight_gradient(&self) -> &[f32] {
        &self.down_projection_weight_gradient
    }

    /// Returns whether Burn fusion was compiled into the executed ROCm backend arm.
    #[must_use]
    pub const fn fusion_enabled(&self) -> bool {
        self.fusion_enabled
    }

    /// Returns the residual and activation-gradient storage dtype.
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
