//! Typed failures shared by the engine-local CubeCL graph probes.

#[path = "graph_error/display.rs"]
mod display;

#[cfg(test)]
#[path = "graph_error/when_graph_error_is_exercised_tests.rs"]
mod when_graph_error_is_exercised_tests;

use kamerton_contracts::v1::ElementDataType;

/// Canonical tensor roles exposed by the CubeCL graph probes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CubeClGraphTensorRole {
    /// Rank-two input entering dense backward.
    DenseInput,
    /// Rank-two `[output,input]` weight entering dense backward.
    DenseWeight,
    /// Rank-one bias represented by the dense bias gradient.
    DenseBias,
    /// Rank-two residual stream entering RMSNorm.
    ResidualStream,
    /// Rank-one learned RMSNorm scale.
    NormalizationScale,
    /// Rank-two block delta entering residual addition.
    DownProjection,
    /// Rank-two up-projection branch entering SwiGLU.
    UpProjection,
    /// Rank-two gate projection entering SiLU.
    GateProjection,
    /// Rank-two stored SiLU result entering SwiGLU.
    SiluGate,
    /// Rank-two arbitrary upstream derivative.
    ResultGradient,
    /// Arbitrary-rank prediction entering mean squared error.
    Prediction,
    /// Arbitrary-rank target entering mean squared error.
    Target,
    /// Rank-zero upstream loss derivative.
    LossGradient,
    /// Rank-two pre-softmax model outputs.
    Logits,
    /// Rank-one unsigned selected-class indices.
    ClassIndex,
    /// Rank-two left matrix operand.
    MatrixLeft,
    /// Rank-two right matrix operand.
    MatrixRight,
    /// Fresh rank-two matrix result.
    MatrixResult,
    /// Arbitrary-rank dtype-conversion source view.
    DTypeConversionSource,
}

impl CubeClGraphTensorRole {
    /// Returns the canonical GRAPH-001 tensor-role identifier.
    #[must_use]
    pub const fn identifier(self) -> &'static str {
        // Unit variants have contiguous declaration-order discriminants; these are not wire codes.
        const NAMES: [&str; 19] = [
            "input",
            "weight",
            "bias",
            "residual_stream",
            "normalization_scale",
            "down_projection",
            "up_projection",
            "gate_projection",
            "silu_gate",
            "result_gradient",
            "prediction",
            "target",
            "loss_gradient",
            "logits",
            "class_index",
            "left",
            "right",
            "result",
            "source",
        ];
        NAMES[self as usize]
    }
}

/// One explicitly stored stage in an arithmetic-unattested CubeCL graph probe.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CubeClGraphStage {
    /// Complete graph input projection.
    InputProjection,
    /// One residual block's up projection.
    UpProjection,
    /// One residual block's gate projection.
    GateProjection,
    /// One residual block's down projection.
    DownProjection,
    /// Stored output-head projection before an optional bias addition.
    OutputProjection,
    /// Complete graph prediction after the optional output-head bias.
    Prediction,
    /// Fresh dense input gradient.
    DenseInputGradient,
    /// Fresh dense `[output,input]` weight gradient.
    DenseWeightGradient,
    /// Fresh dense bias gradient.
    DenseBiasGradient,
    /// Per-row RMSNorm mean square.
    RmsMeanSquare,
    /// Per-row mean square plus epsilon.
    RmsRootArgument,
    /// Per-row reciprocal root-mean-square statistic.
    RmsInverseRootMeanSquare,
    /// Gain-scaled RMSNorm result.
    RmsNormalized,
    /// Per-row normalized-gradient projection.
    RmsNormalizedGradientProjection,
    /// Per-row cubed reciprocal root-mean-square statistic.
    RmsInverseRootMeanSquareCubed,
    /// RMSNorm residual-stream gradient.
    RmsResidualStreamGradient,
    /// RMSNorm learned-scale gradient.
    RmsNormalizationScaleGradient,
    /// Fresh residual-addition result.
    NextResidualStream,
    /// Gradient for the residual identity edge.
    ResidualStreamGradient,
    /// Gradient for the block down-projection edge.
    DownProjectionGradient,
    /// Stored prediction-minus-target difference.
    MeanSquaredErrorDifference,
    /// Stored squared prediction error.
    MeanSquaredErrorSquaredDifference,
    /// Rank-zero all-element mean-squared-error loss.
    MeanSquaredErrorLoss,
    /// Stored local prediction derivative before applying the upstream scalar.
    MeanSquaredErrorLocalPredictionGradient,
    /// Final mean-squared-error prediction gradient.
    MeanSquaredErrorPredictionGradient,
    /// Per-row maximum used to stabilize softmax.
    SoftmaxRowMaximum,
    /// Maximum-subtracted logits.
    SoftmaxShiftedLogit,
    /// Exponentials of maximum-subtracted logits.
    SoftmaxExponential,
    /// Per-row ascending exponential sum.
    SoftmaxDenominator,
    /// Fresh row-normalized softmax probabilities.
    SoftmaxProbability,
    /// Natural logarithm of each softmax denominator.
    SoftmaxLogDenominator,
    /// Per-row maximum minus the selected logit.
    SoftmaxSelectedLogitDelta,
    /// Per-row cross-entropy loss before batch reduction.
    SoftmaxRowLoss,
    /// Fresh rank-zero batch-mean cross-entropy loss.
    SoftmaxCrossEntropyLoss,
    /// Probability minus the selected-class indicator.
    SoftmaxCenteredProbability,
    /// Centered probability divided by batch size.
    SoftmaxMeanGradient,
    /// Fresh logits gradient after upstream scaling.
    SoftmaxLogitsGradient,
    /// Fresh matrix-multiplication result.
    MatrixMultiplicationResult,
    /// Fresh canonical dtype-conversion result.
    DTypeConversionResult,
    /// Sigmoid of the gate projection.
    SigmoidGate,
    /// Stored SiLU gate.
    SiluGate,
    /// SwiGLU gated activation.
    GatedActivation,
    /// SwiGLU up-projection gradient.
    UpProjectionGradient,
    /// SwiGLU derivative supplied to SiLU.
    SiluGateGradient,
    /// Composed SiLU gate-projection gradient.
    GateProjectionGradient,
}

impl CubeClGraphStage {
    /// Returns a stable diagnostic identifier for this stored stage.
    #[must_use]
    pub const fn identifier(self) -> &'static str {
        // Unit variants have contiguous declaration-order discriminants; these are not wire codes.
        const NAMES: [&str; 45] = [
            "input_projection",
            "up_projection",
            "gate_projection",
            "down_projection",
            "output_projection",
            "prediction",
            "dense_input_gradient",
            "dense_weight_gradient",
            "dense_bias_gradient",
            "rms_mean_square",
            "rms_root_argument",
            "rms_inverse_root_mean_square",
            "rms_normalized",
            "rms_normalized_gradient_projection",
            "rms_inverse_root_mean_square_cubed",
            "rms_residual_stream_gradient",
            "rms_normalization_scale_gradient",
            "next_residual_stream",
            "residual_stream_gradient",
            "down_projection_gradient",
            "mean_squared_error_difference",
            "mean_squared_error_squared_difference",
            "mean_squared_error_loss",
            "mean_squared_error_local_prediction_gradient",
            "mean_squared_error_prediction_gradient",
            "softmax_row_maximum",
            "softmax_shifted_logit",
            "softmax_exponential",
            "softmax_denominator",
            "softmax_probability",
            "softmax_log_denominator",
            "softmax_selected_logit_delta",
            "softmax_row_loss",
            "softmax_cross_entropy_loss",
            "softmax_centered_probability",
            "softmax_mean_gradient",
            "softmax_logits_gradient",
            "matrix_multiplication_result",
            "dtype_conversion_result",
            "sigmoid_gate",
            "silu_gate",
            "gated_activation",
            "up_projection_gradient",
            "silu_gate_gradient",
            "gate_projection_gradient",
        ];
        NAMES[self as usize]
    }
}

/// Failure to validate or execute one manual CubeCL graph probe.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CubeClGraphError {
    /// A tensor shape does not have the required rank.
    InvalidRank {
        /// Tensor role whose rank was rejected.
        role: CubeClGraphTensorRole,
        /// Required rank.
        expected: usize,
        /// Observed rank.
        actual: usize,
    },
    /// A shared-contract dimension cannot be represented on this host.
    HostDimensionOutOfRange {
        /// Tensor role containing the dimension.
        role: CubeClGraphTensorRole,
        /// Exact shared-contract dimension.
        dimension: u64,
    },
    /// A shared-contract element count cannot be represented on this host.
    HostElementCountOutOfRange {
        /// Tensor role containing the count.
        role: CubeClGraphTensorRole,
        /// Exact shared-contract count.
        element_count: u64,
    },
    /// Borrowed host storage does not match its semantic shape.
    ElementCountMismatch {
        /// Tensor role whose storage was rejected.
        role: CubeClGraphTensorRole,
        /// Required host element count.
        expected: usize,
        /// Observed host element count.
        actual: usize,
    },
    /// Matrix operands disagree on the contracted dimension.
    SharedDimensionMismatch {
        /// Left operand column count.
        left: u64,
        /// Right operand row count.
        right: u64,
    },
    /// Score rows and selected-class entries disagree on batch size.
    SoftmaxBatchSizeMismatch {
        /// Number of score or probability rows.
        score_batch_size: usize,
        /// Number of selected-class entries.
        class_index_batch_size: usize,
    },
    /// A selected class is outside the score row width.
    ClassIndexOutOfRange {
        /// Zero-based batch row containing the invalid class.
        batch_index: usize,
        /// Exact rejected unsigned class value.
        class_index: u32,
        /// Number of classes in each row.
        output_width: usize,
    },
    /// A synchronized softmax denominator is not strictly positive.
    NonPositiveSoftmaxDenominator {
        /// Zero-based batch row containing the invalid denominator.
        batch_index: usize,
    },
    /// The host-only retained probability has already been consumed.
    StaleOrMissingSoftmaxProbability,
    /// Matrix result dimensions overflow the shared shape contract.
    MatrixResultShapeOutOfRange {
        /// Result row count.
        output_rows: u64,
        /// Result column count.
        output_columns: u64,
    },
    /// Destination dtype is outside the frozen conversion routes.
    UnsupportedDestinationDataType {
        /// Exact rejected destination identity.
        destination: ElementDataType,
    },
    /// Source dtype is unsupported for the selected destination route.
    UnsupportedSourceDataType {
        /// Exact rejected source identity.
        source: ElementDataType,
        /// Already-admitted destination identity.
        destination: ElementDataType,
    },
    /// One direct source-view stride is zero.
    ZeroViewStride {
        /// Zero-based logical axis containing the invalid stride.
        axis: usize,
    },
    /// Direct source-view address arithmetic overflowed this host.
    ViewExtentOverflow,
    /// A direct source view addresses outside its borrowed storage.
    ViewOutOfBounds {
        /// Largest addressed zero-based storage element.
        maximum_address: usize,
        /// Complete borrowed storage extent in elements.
        storage_extent: usize,
    },
    /// Direct source-view strides do not prove distinct logical elements are nonoverlapping.
    OverlappingViewElements,
    /// RMSNorm epsilon is not finite and strictly positive binary32.
    InvalidRmsEpsilon {
        /// Exact rejected binary32 representation.
        value_bits: u32,
    },
    /// A borrowed host tensor contains a nonfinite value.
    NonFiniteHostInput {
        /// Tensor role containing the value.
        role: CubeClGraphTensorRole,
        /// Zero-based element index in canonical contiguous order.
        index: usize,
    },
    /// A stored output extent cannot be represented by CubeCL's launch grid.
    DispatchGridOutOfRange {
        /// Exact stored stage.
        stage: CubeClGraphStage,
        /// Required number of work units.
        element_count: usize,
    },
    /// An allocation byte count overflowed the host address domain.
    AllocationByteCountOutOfRange {
        /// Exact stored stage.
        stage: CubeClGraphStage,
        /// Required number of physical storage elements.
        element_count: usize,
    },
    /// CubeCL did not expose native binary32 storage to the selected runtime.
    NativeBinary32Unavailable,
    /// CubeCL rejected a runtime operation after host validation succeeded.
    Runtime {
        /// Stable operation name.
        operation: &'static str,
        /// Runtime-provided diagnostic.
        detail: String,
    },
    /// Synchronized readback returned an unexpected byte extent.
    ReadbackByteCountMismatch {
        /// Exact stored stage.
        stage: CubeClGraphStage,
        /// Required byte count.
        expected: usize,
        /// Observed byte count.
        actual: usize,
    },
    /// An explicitly stored graph stage contains a nonfinite value.
    NonFiniteMaterialized {
        /// Exact rejected graph stage.
        stage: CubeClGraphStage,
        /// Zero-based element index in canonical contiguous order.
        index: usize,
    },
}

impl std::error::Error for CubeClGraphError {}
