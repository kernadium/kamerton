//! Typed public boundary of the resident ROCm RMSNorm training segment.

use burn::tensor::bf16;
use kamerton_contracts::v1::{ElementDataType, TensorShape};

use super::super::BurnParameterGenerationId;

/// Fresh outputs from one resident bfloat16 RMSNorm forward/backward phase.
#[derive(Clone, Debug, PartialEq)]
pub struct BurnRmsNormTrainingResult {
    pub(super) shape: TensorShape,
    pub(super) parameter_generation_id: BurnParameterGenerationId,
    pub(super) normalized: Vec<bf16>,
    pub(super) mean_square: Vec<f32>,
    pub(super) inverse_root_mean_square: Vec<f32>,
    pub(super) residual_stream_gradient: Vec<bf16>,
    pub(super) normalization_scale_gradient: Vec<f32>,
    pub(super) fusion_enabled: bool,
}

impl BurnRmsNormTrainingResult {
    /// Returns the fresh `[batch,model_width]` result shape.
    #[must_use]
    pub const fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Returns the exact parameter generation consumed by the segment.
    #[must_use]
    pub const fn parameter_generation_id(&self) -> &BurnParameterGenerationId {
        &self.parameter_generation_id
    }

    /// Returns the bfloat16 normalized activation with exact retained storage bits.
    #[must_use]
    pub fn normalized(&self) -> &[bf16] {
        &self.normalized
    }

    /// Returns the fp32 per-row mean-square statistic.
    #[must_use]
    pub fn mean_square(&self) -> &[f32] {
        &self.mean_square
    }

    /// Returns the fp32 per-row inverse-root-mean-square statistic.
    #[must_use]
    pub fn inverse_root_mean_square(&self) -> &[f32] {
        &self.inverse_root_mean_square
    }

    /// Returns the bfloat16 residual-stream gradient with exact retained storage bits.
    #[must_use]
    pub fn residual_stream_gradient(&self) -> &[bf16] {
        &self.residual_stream_gradient
    }

    /// Returns the fp32 gradient for the retained fp32 normalization-scale master.
    #[must_use]
    pub fn normalization_scale_gradient(&self) -> &[f32] {
        &self.normalization_scale_gradient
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

    /// Returns the statistic, master, and parameter-gradient storage dtype.
    #[must_use]
    pub const fn wide_data_type(&self) -> ElementDataType {
        ElementDataType::Binary32
    }
}
