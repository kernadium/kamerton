//! Stable graph diagnostic identifiers retained across module decomposition.

use super::{BurnGraphStage, BurnGraphTensorRole};

const ROLE_IDENTIFIERS: [(BurnGraphTensorRole, &str); 26] = [
    (BurnGraphTensorRole::DenseInput, "input"),
    (BurnGraphTensorRole::ResidualStream, "residual_stream"),
    (
        BurnGraphTensorRole::NormalizationScale,
        "normalization_scale",
    ),
    (
        BurnGraphTensorRole::InverseRootMeanSquare,
        "inverse_root_mean_square",
    ),
    (BurnGraphTensorRole::DownProjection, "down_projection"),
    (
        BurnGraphTensorRole::DownProjectionWeight,
        "down_projection_weight",
    ),
    (BurnGraphTensorRole::UpProjection, "up_projection"),
    (
        BurnGraphTensorRole::UpProjectionWeight,
        "up_projection_weight",
    ),
    (BurnGraphTensorRole::GateProjection, "gate_projection"),
    (
        BurnGraphTensorRole::GateProjectionWeight,
        "gate_projection_weight",
    ),
    (BurnGraphTensorRole::SiluGate, "silu_gate"),
    (BurnGraphTensorRole::UpInputGradient, "up_input_gradient"),
    (
        BurnGraphTensorRole::GateInputGradient,
        "gate_input_gradient",
    ),
    (
        BurnGraphTensorRole::ResidualIdentityGradient,
        "residual_identity_gradient",
    ),
    (
        BurnGraphTensorRole::NormalizationInputGradient,
        "normalization_input_gradient",
    ),
    (BurnGraphTensorRole::ResultGradient, "result_gradient"),
    (BurnGraphTensorRole::Prediction, "prediction"),
    (BurnGraphTensorRole::Target, "target"),
    (BurnGraphTensorRole::LossGradient, "loss_gradient"),
    (BurnGraphTensorRole::DTypeConversionSource, "source"),
    (BurnGraphTensorRole::MatrixLeftOperand, "left"),
    (BurnGraphTensorRole::MatrixRightOperand, "right"),
    (BurnGraphTensorRole::MatrixMultiplicationResult, "result"),
    (BurnGraphTensorRole::SoftmaxLogits, "logits"),
    (BurnGraphTensorRole::ClassIndex, "class_index"),
    (
        BurnGraphTensorRole::SoftmaxProbability,
        "softmax_probability",
    ),
];

#[test]
fn should_preserve_every_role_identifier() {
    // Given: the explicit enum-to-wire mapping, independent of the ordinal table.
    // When: project each declared role to its wire identity.
    for (value, identity) in ROLE_IDENTIFIERS {
        let observed = value.identifier();
        // Then: the exact diagnostic identity is retained.
        assert_eq!(observed, identity);
    }
}

const STAGE_IDENTIFIERS: [(BurnGraphStage, &str); 51] = [
    (BurnGraphStage::Prediction, "prediction"),
    (BurnGraphStage::NextResidualStream, "next_residual_stream"),
    (
        BurnGraphStage::ResidualObjectiveTerms,
        "residual_objective_terms",
    ),
    (BurnGraphStage::ResidualObjective, "residual_objective"),
    (
        BurnGraphStage::ResidualStreamGradient,
        "residual_stream_gradient",
    ),
    (
        BurnGraphStage::DownProjectionGradient,
        "down_projection_gradient",
    ),
    (BurnGraphStage::NormalizedGradient, "normalized_gradient"),
    (
        BurnGraphStage::MeanSquaredErrorDifference,
        "mean_squared_error_difference",
    ),
    (
        BurnGraphStage::MeanSquaredErrorSquaredDifference,
        "mean_squared_error_squared_difference",
    ),
    (
        BurnGraphStage::MeanSquaredErrorLoss,
        "mean_squared_error_loss",
    ),
    (
        BurnGraphStage::MeanSquaredErrorObjective,
        "mean_squared_error_objective",
    ),
    (
        BurnGraphStage::MeanSquaredErrorPredictionGradient,
        "mean_squared_error_prediction_gradient",
    ),
    (
        BurnGraphStage::DTypeConversionResult,
        "dtype_conversion_result",
    ),
    (
        BurnGraphStage::MatrixMultiplicationResult,
        "matrix_multiplication_result",
    ),
    (
        BurnGraphStage::MatrixMultiplicationObjectiveTerms,
        "matrix_multiplication_objective_terms",
    ),
    (
        BurnGraphStage::MatrixMultiplicationObjective,
        "matrix_multiplication_objective",
    ),
    (BurnGraphStage::MatrixLeftGradient, "matrix_left_gradient"),
    (BurnGraphStage::MatrixRightGradient, "matrix_right_gradient"),
    (BurnGraphStage::SoftmaxProbability, "softmax_probability"),
    (
        BurnGraphStage::SoftmaxLogProbability,
        "softmax_log_probability",
    ),
    (
        BurnGraphStage::SoftmaxSelectedLogProbability,
        "softmax_selected_log_probability",
    ),
    (
        BurnGraphStage::SoftmaxCrossEntropyLoss,
        "softmax_cross_entropy_loss",
    ),
    (
        BurnGraphStage::SoftmaxCenteredProbability,
        "softmax_centered_probability",
    ),
    (
        BurnGraphStage::SoftmaxMeanLogitsGradient,
        "softmax_mean_logits_gradient",
    ),
    (
        BurnGraphStage::SoftmaxLogitsGradient,
        "softmax_logits_gradient",
    ),
    (BurnGraphStage::RmsResidualSquare, "rms_residual_square"),
    (BurnGraphStage::RmsMeanSquare, "rms_mean_square"),
    (BurnGraphStage::RmsRootArgument, "rms_root_argument"),
    (BurnGraphStage::RmsRoot, "rms_root"),
    (
        BurnGraphStage::RmsInverseRootMeanSquare,
        "rms_inverse_root_mean_square",
    ),
    (
        BurnGraphStage::RmsScaledResidualStream,
        "rms_scaled_residual_stream",
    ),
    (BurnGraphStage::RmsNormalized, "rms_normalized"),
    (BurnGraphStage::UpProjection, "up_projection"),
    (BurnGraphStage::GateProjection, "gate_projection"),
    (BurnGraphStage::RmsObjectiveTerms, "rms_objective_terms"),
    (BurnGraphStage::RmsObjective, "rms_objective"),
    (
        BurnGraphStage::RmsResidualStreamGradient,
        "rms_residual_stream_gradient",
    ),
    (
        BurnGraphStage::RmsNormalizationScaleGradient,
        "rms_normalization_scale_gradient",
    ),
    (BurnGraphStage::SigmoidGate, "sigmoid_gate"),
    (BurnGraphStage::SiluGate, "silu_gate"),
    (BurnGraphStage::GatedActivation, "gated_activation"),
    (BurnGraphStage::SiluObjectiveTerms, "silu_objective_terms"),
    (BurnGraphStage::SiluObjective, "silu_objective"),
    (
        BurnGraphStage::SwiGluObjectiveTerms,
        "swiglu_objective_terms",
    ),
    (BurnGraphStage::SwiGluObjective, "swiglu_objective"),
    (
        BurnGraphStage::UpProjectionGradient,
        "up_projection_gradient",
    ),
    (BurnGraphStage::SiluGateGradient, "silu_gate_gradient"),
    (
        BurnGraphStage::GateProjectionGradient,
        "gate_projection_gradient",
    ),
    (
        BurnGraphStage::UpProjectionWeightGradient,
        "up_projection_weight_gradient",
    ),
    (
        BurnGraphStage::GateProjectionWeightGradient,
        "gate_projection_weight_gradient",
    ),
    (
        BurnGraphStage::DownProjectionWeightGradient,
        "down_projection_weight_gradient",
    ),
];

#[test]
fn should_preserve_every_stage_identifier() {
    // Given: the explicit enum-to-wire mapping, independent of the ordinal table.
    // When: project each declared stage to its wire identity.
    for (value, identity) in STAGE_IDENTIFIERS {
        let observed = value.identifier();
        // Then: the exact diagnostic identity is retained.
        assert_eq!(observed, identity);
    }
}
