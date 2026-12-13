//! Stable diagnostic identities, independent of Burn runtime state.

/// One explicitly materialized stage in an unattested Burn graph probe.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BurnGraphStage {
    /// Fresh complete-graph prediction at the public forward boundary.
    Prediction,
    /// Fresh residual-addition result.
    NextResidualStream,
    /// Elementwise residual-result/upstream-gradient product.
    ResidualObjectiveTerms,
    /// Scalar residual autodiff objective.
    ResidualObjective,
    /// Fresh residual-stream gradient at an identity or block-input boundary.
    ResidualStreamGradient,
    /// Gradient for the block down-projection edge.
    DownProjectionGradient,
    /// Fresh merge of the up- and gate-projection input gradients.
    NormalizedGradient,
    /// Stored prediction-minus-target difference.
    MeanSquaredErrorDifference,
    /// Stored squared prediction error.
    MeanSquaredErrorSquaredDifference,
    /// Rank-zero all-element mean-squared-error loss.
    MeanSquaredErrorLoss,
    /// Upstream-scaled scalar mean-squared-error autodiff objective.
    MeanSquaredErrorObjective,
    /// Fresh mean-squared-error prediction gradient.
    MeanSquaredErrorPredictionGradient,
    /// Fresh canonical dtype-conversion result.
    DTypeConversionResult,
    /// Fresh matrix-multiplication result.
    MatrixMultiplicationResult,
    /// Elementwise matrix-result/result-gradient product.
    MatrixMultiplicationObjectiveTerms,
    /// Scalar matrix-multiplication autodiff objective.
    MatrixMultiplicationObjective,
    /// Fresh left-operand gradient.
    MatrixLeftGradient,
    /// Fresh right-operand gradient.
    MatrixRightGradient,
    /// Fresh row-normalized softmax probability cache payload.
    SoftmaxProbability,
    /// Stable row-wise log-softmax result.
    SoftmaxLogProbability,
    /// Selected log probability for each batch row.
    SoftmaxSelectedLogProbability,
    /// Fresh rank-zero batch-mean softmax-cross-entropy loss.
    SoftmaxCrossEntropyLoss,
    /// Probability after selected-class indicator subtraction.
    SoftmaxCenteredProbability,
    /// Batch-mean logits gradient before upstream scaling.
    SoftmaxMeanLogitsGradient,
    /// Fresh upstream-scaled logits gradient.
    SoftmaxLogitsGradient,
    /// Elementwise residual square before RMSNorm reduction.
    RmsResidualSquare,
    /// Per-row RMSNorm mean square.
    RmsMeanSquare,
    /// Mean square plus epsilon.
    RmsRootArgument,
    /// Square root of the RMSNorm root argument.
    RmsRoot,
    /// Per-row reciprocal root-mean-square statistic.
    RmsInverseRootMeanSquare,
    /// Residual stream multiplied by the reciprocal statistic.
    RmsScaledResidualStream,
    /// Gain-scaled RMSNorm result.
    RmsNormalized,
    /// Stored first-block up-projection result.
    UpProjection,
    /// Stored first-block gate-projection result.
    GateProjection,
    /// Elementwise RMSNorm result/upstream-gradient product.
    RmsObjectiveTerms,
    /// Scalar RMSNorm autodiff objective.
    RmsObjective,
    /// RMSNorm residual-stream gradient.
    RmsResidualStreamGradient,
    /// RMSNorm learned-scale gradient.
    RmsNormalizationScaleGradient,
    /// Sigmoid of the gate projection.
    SigmoidGate,
    /// Stored SiLU gate.
    SiluGate,
    /// SwiGLU gated activation.
    GatedActivation,
    /// Elementwise SiLU-result/intermediate-gradient product.
    SiluObjectiveTerms,
    /// Scalar SiLU autodiff objective.
    SiluObjective,
    /// Elementwise gated-activation/upstream-gradient product.
    SwiGluObjectiveTerms,
    /// Scalar SwiGLU autodiff objective.
    SwiGluObjective,
    /// SwiGLU up-projection gradient.
    UpProjectionGradient,
    /// SwiGLU derivative supplied to SiLU.
    SiluGateGradient,
    /// Composed SiLU gate-projection gradient.
    GateProjectionGradient,
    /// Gradient for the first-block fp32 up-projection weight master.
    UpProjectionWeightGradient,
    /// Gradient for the first-block fp32 gate-projection weight master.
    GateProjectionWeightGradient,
    /// Gradient for the first-block fp32 down-projection weight master.
    DownProjectionWeightGradient,
}

impl BurnGraphStage {
    /// Returns a stable diagnostic identifier for this materialized stage.
    #[must_use]
    pub const fn identifier(self) -> &'static str {
        // This fieldless enum is declared in exactly this diagnostic-identifier order.
        let identifiers = [
            "prediction",
            "next_residual_stream",
            "residual_objective_terms",
            "residual_objective",
            "residual_stream_gradient",
            "down_projection_gradient",
            "normalized_gradient",
            "mean_squared_error_difference",
            "mean_squared_error_squared_difference",
            "mean_squared_error_loss",
            "mean_squared_error_objective",
            "mean_squared_error_prediction_gradient",
            "dtype_conversion_result",
            "matrix_multiplication_result",
            "matrix_multiplication_objective_terms",
            "matrix_multiplication_objective",
            "matrix_left_gradient",
            "matrix_right_gradient",
            "softmax_probability",
            "softmax_log_probability",
            "softmax_selected_log_probability",
            "softmax_cross_entropy_loss",
            "softmax_centered_probability",
            "softmax_mean_logits_gradient",
            "softmax_logits_gradient",
            "rms_residual_square",
            "rms_mean_square",
            "rms_root_argument",
            "rms_root",
            "rms_inverse_root_mean_square",
            "rms_scaled_residual_stream",
            "rms_normalized",
            "up_projection",
            "gate_projection",
            "rms_objective_terms",
            "rms_objective",
            "rms_residual_stream_gradient",
            "rms_normalization_scale_gradient",
            "sigmoid_gate",
            "silu_gate",
            "gated_activation",
            "silu_objective_terms",
            "silu_objective",
            "swiglu_objective_terms",
            "swiglu_objective",
            "up_projection_gradient",
            "silu_gate_gradient",
            "gate_projection_gradient",
            "up_projection_weight_gradient",
            "gate_projection_weight_gradient",
            "down_projection_weight_gradient",
        ];
        identifiers[self as usize]
    }
}
