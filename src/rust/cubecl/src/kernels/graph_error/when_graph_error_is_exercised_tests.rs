//! Exact stable names for all engine-local graph roles and stored stages.

use super::{CubeClGraphStage, CubeClGraphTensorRole};

#[test]
fn should_preserve_every_tensor_role_identifier() {
    // Given: every existing typed variant and its retained diagnostic spelling.
    let cases = [
        (CubeClGraphTensorRole::DenseInput, "input"),
        (CubeClGraphTensorRole::DenseWeight, "weight"),
        (CubeClGraphTensorRole::DenseBias, "bias"),
        (CubeClGraphTensorRole::ResidualStream, "residual_stream"),
        (
            CubeClGraphTensorRole::NormalizationScale,
            "normalization_scale",
        ),
        (CubeClGraphTensorRole::DownProjection, "down_projection"),
        (CubeClGraphTensorRole::UpProjection, "up_projection"),
        (CubeClGraphTensorRole::GateProjection, "gate_projection"),
        (CubeClGraphTensorRole::SiluGate, "silu_gate"),
        (CubeClGraphTensorRole::ResultGradient, "result_gradient"),
        (CubeClGraphTensorRole::Prediction, "prediction"),
        (CubeClGraphTensorRole::Target, "target"),
        (CubeClGraphTensorRole::LossGradient, "loss_gradient"),
        (CubeClGraphTensorRole::Logits, "logits"),
        (CubeClGraphTensorRole::ClassIndex, "class_index"),
        (CubeClGraphTensorRole::MatrixLeft, "left"),
        (CubeClGraphTensorRole::MatrixRight, "right"),
        (CubeClGraphTensorRole::MatrixResult, "result"),
        (CubeClGraphTensorRole::DTypeConversionSource, "source"),
    ];
    // When: every tensor-role variant is projected to its identifier.
    // Then: the exact original role spelling is preserved.
    for (value, expected) in cases {
        assert_eq!(value.identifier(), expected);
    }
}

const STAGE_CASES: [(CubeClGraphStage, &str); 45] = [
    (CubeClGraphStage::InputProjection, "input_projection"),
    (CubeClGraphStage::UpProjection, "up_projection"),
    (CubeClGraphStage::GateProjection, "gate_projection"),
    (CubeClGraphStage::DownProjection, "down_projection"),
    (CubeClGraphStage::OutputProjection, "output_projection"),
    (CubeClGraphStage::Prediction, "prediction"),
    (CubeClGraphStage::DenseInputGradient, "dense_input_gradient"),
    (
        CubeClGraphStage::DenseWeightGradient,
        "dense_weight_gradient",
    ),
    (CubeClGraphStage::DenseBiasGradient, "dense_bias_gradient"),
    (CubeClGraphStage::RmsMeanSquare, "rms_mean_square"),
    (CubeClGraphStage::RmsRootArgument, "rms_root_argument"),
    (
        CubeClGraphStage::RmsInverseRootMeanSquare,
        "rms_inverse_root_mean_square",
    ),
    (CubeClGraphStage::RmsNormalized, "rms_normalized"),
    (
        CubeClGraphStage::RmsNormalizedGradientProjection,
        "rms_normalized_gradient_projection",
    ),
    (
        CubeClGraphStage::RmsInverseRootMeanSquareCubed,
        "rms_inverse_root_mean_square_cubed",
    ),
    (
        CubeClGraphStage::RmsResidualStreamGradient,
        "rms_residual_stream_gradient",
    ),
    (
        CubeClGraphStage::RmsNormalizationScaleGradient,
        "rms_normalization_scale_gradient",
    ),
    (CubeClGraphStage::NextResidualStream, "next_residual_stream"),
    (
        CubeClGraphStage::ResidualStreamGradient,
        "residual_stream_gradient",
    ),
    (
        CubeClGraphStage::DownProjectionGradient,
        "down_projection_gradient",
    ),
    (
        CubeClGraphStage::MeanSquaredErrorDifference,
        "mean_squared_error_difference",
    ),
    (
        CubeClGraphStage::MeanSquaredErrorSquaredDifference,
        "mean_squared_error_squared_difference",
    ),
    (
        CubeClGraphStage::MeanSquaredErrorLoss,
        "mean_squared_error_loss",
    ),
    (
        CubeClGraphStage::MeanSquaredErrorLocalPredictionGradient,
        "mean_squared_error_local_prediction_gradient",
    ),
    (
        CubeClGraphStage::MeanSquaredErrorPredictionGradient,
        "mean_squared_error_prediction_gradient",
    ),
    (CubeClGraphStage::SoftmaxRowMaximum, "softmax_row_maximum"),
    (
        CubeClGraphStage::SoftmaxShiftedLogit,
        "softmax_shifted_logit",
    ),
    (CubeClGraphStage::SoftmaxExponential, "softmax_exponential"),
    (CubeClGraphStage::SoftmaxDenominator, "softmax_denominator"),
    (CubeClGraphStage::SoftmaxProbability, "softmax_probability"),
    (
        CubeClGraphStage::SoftmaxLogDenominator,
        "softmax_log_denominator",
    ),
    (
        CubeClGraphStage::SoftmaxSelectedLogitDelta,
        "softmax_selected_logit_delta",
    ),
    (CubeClGraphStage::SoftmaxRowLoss, "softmax_row_loss"),
    (
        CubeClGraphStage::SoftmaxCrossEntropyLoss,
        "softmax_cross_entropy_loss",
    ),
    (
        CubeClGraphStage::SoftmaxCenteredProbability,
        "softmax_centered_probability",
    ),
    (
        CubeClGraphStage::SoftmaxMeanGradient,
        "softmax_mean_gradient",
    ),
    (
        CubeClGraphStage::SoftmaxLogitsGradient,
        "softmax_logits_gradient",
    ),
    (
        CubeClGraphStage::MatrixMultiplicationResult,
        "matrix_multiplication_result",
    ),
    (
        CubeClGraphStage::DTypeConversionResult,
        "dtype_conversion_result",
    ),
    (CubeClGraphStage::SigmoidGate, "sigmoid_gate"),
    (CubeClGraphStage::SiluGate, "silu_gate"),
    (CubeClGraphStage::GatedActivation, "gated_activation"),
    (
        CubeClGraphStage::UpProjectionGradient,
        "up_projection_gradient",
    ),
    (CubeClGraphStage::SiluGateGradient, "silu_gate_gradient"),
    (
        CubeClGraphStage::GateProjectionGradient,
        "gate_projection_gradient",
    ),
];

#[test]
fn should_preserve_every_stored_stage_identifier() {
    // Given: every existing typed variant and its retained diagnostic spelling.

    // When: every stored-stage variant is projected to its identifier.
    // Then: the exact original stage spelling is preserved.
    for (value, expected) in STAGE_CASES {
        assert_eq!(value.identifier(), expected);
    }
}
