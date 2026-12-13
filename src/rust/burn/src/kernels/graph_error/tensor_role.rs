//! Stable diagnostic identities, independent of Burn runtime state.

/// Canonical tensor roles exposed by the Burn graph probes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BurnGraphTensorRole {
    /// Rank-two input batch entering the model projection.
    DenseInput,
    /// Rank-two residual stream entering RMSNorm.
    ResidualStream,
    /// Rank-one learned RMSNorm scale.
    NormalizationScale,
    /// Rank-one retained reciprocal RMSNorm statistic.
    InverseRootMeanSquare,
    /// Rank-two block delta entering residual addition.
    DownProjection,
    /// Rank-two learned down-projection weight.
    DownProjectionWeight,
    /// Rank-two up-projection branch entering SwiGLU.
    UpProjection,
    /// Rank-two learned up-projection weight.
    UpProjectionWeight,
    /// Rank-two gate projection entering SiLU.
    GateProjection,
    /// Rank-two learned gate-projection weight.
    GateProjectionWeight,
    /// Rank-two stored SiLU result entering SwiGLU.
    SiluGate,
    /// Rank-two up-projection input gradient entering the normalized-gradient merge.
    UpInputGradient,
    /// Rank-two gate-projection input gradient entering the normalized-gradient merge.
    GateInputGradient,
    /// Rank-two residual identity-edge gradient entering the block-input merge.
    ResidualIdentityGradient,
    /// Rank-two RMSNorm input gradient entering the block-input merge.
    NormalizationInputGradient,
    /// Rank-two arbitrary upstream derivative.
    ResultGradient,
    /// Arbitrary-rank prediction entering mean squared error.
    Prediction,
    /// Arbitrary-rank target entering mean squared error.
    Target,
    /// Rank-zero upstream loss derivative.
    LossGradient,
    /// Arbitrary-rank dtype-conversion source.
    DTypeConversionSource,
    /// Left rank-two matrix operand.
    MatrixLeftOperand,
    /// Right rank-two matrix operand.
    MatrixRightOperand,
    /// Fresh rank-two matrix-multiplication result.
    MatrixMultiplicationResult,
    /// Rank-two softmax-cross-entropy logits.
    SoftmaxLogits,
    /// Rank-one unsigned class target.
    ClassIndex,
    /// Retained softmax probability consumed by backward.
    SoftmaxProbability,
}

impl BurnGraphTensorRole {
    /// Returns the canonical GRAPH-001 tensor-role identifier.
    #[must_use]
    pub const fn identifier(self) -> &'static str {
        // This fieldless enum is declared in exactly this diagnostic-identifier order.
        let identifiers = [
            "input",
            "residual_stream",
            "normalization_scale",
            "inverse_root_mean_square",
            "down_projection",
            "down_projection_weight",
            "up_projection",
            "up_projection_weight",
            "gate_projection",
            "gate_projection_weight",
            "silu_gate",
            "up_input_gradient",
            "gate_input_gradient",
            "residual_identity_gradient",
            "normalization_input_gradient",
            "result_gradient",
            "prediction",
            "target",
            "loss_gradient",
            "source",
            "left",
            "right",
            "result",
            "logits",
            "class_index",
            "softmax_probability",
        ];
        identifiers[self as usize]
    }
}
