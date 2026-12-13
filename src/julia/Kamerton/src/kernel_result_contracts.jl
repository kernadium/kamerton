# Backend-neutral result contracts and epsilon admission; scalar execution stays private.

# Stable facade bindings exist before either engine's owned method implementation is loaded.
function dtype_conversion end
function matrix_multiplication end
function dense_forward end
function dense_backward end
function rms_norm_forward end
function rms_norm_backward end
function silu_forward end
function silu_backward end
function swiglu_forward end
function swiglu_backward end
function residual_forward end
function residual_backward end
function mean_squared_error_forward end
function mean_squared_error_backward end
function softmax_cross_entropy_forward end
function softmax_cross_entropy_backward end

"""One fresh matrix product and the exact direct-layout execution observations."""
struct MatrixMultiplicationResult{Result}
    result::Result
    left_view_class::Symbol
    right_view_class::Symbol
    execution_disposition::String
    materialization_record_count::Int
end

"""Fresh mixed-storage gradients produced by one GRAPH-001 affine projection."""
struct DenseBackwardResult{
    InputGradient<:AbstractMatrix,
    WeightGradient<:AbstractMatrix,
    BiasGradient<:AbstractVector,
}
    input_gradient::InputGradient
    weight_gradient::WeightGradient
    bias_gradient::BiasGradient
end

"""Gain-only RMSNorm output and the fp32 statistics retained for reverse evaluation."""
struct RmsNormForwardResult{
    Normalized<:AbstractMatrix,
    MeanSquare<:AbstractVector,
    InverseRootMeanSquare<:AbstractVector,
}
    normalized::Normalized
    mean_square::MeanSquare
    inverse_root_mean_square::InverseRootMeanSquare
end

"""Compute-storage input gradient and fp32 normalization-scale gradient."""
struct RmsNormBackwardResult{
    InputGradient<:AbstractMatrix,
    NormalizationScaleGradient<:AbstractVector,
}
    input_gradient::InputGradient
    normalization_scale_gradient::NormalizationScaleGradient
end

function _rms_norm_compute_epsilon(rms_epsilon)
    rms_epsilon isa AbstractFloat || throw(
        OperatorError(
            :invalid_epsilon,
            "rms_norm_forward epsilon must be an exact floating value",
        ),
    )
    epsilon = try
        Float64(rms_epsilon)
    catch
        throw(
            OperatorError(
                :invalid_epsilon,
                "rms_norm_forward epsilon must be representable in fp64",
            ),
        )
    end
    isfinite(epsilon) && epsilon > 0.0 || throw(
        OperatorError(
            :invalid_epsilon,
            "rms_norm_forward epsilon must be finite and positive",
        ),
    )
    compute_epsilon = Float32(epsilon)
    isfinite(compute_epsilon) && compute_epsilon > 0.0f0 || throw(
        OperatorError(
            :invalid_epsilon,
            "rms_norm_forward epsilon must be representable as positive finite fp32",
        ),
    )
    return compute_epsilon
end

"""Fresh gradients for both stored GRAPH-001 SwiGLU operands."""
struct SwiGluBackwardResult{
    UpProjectionGradient<:AbstractMatrix,
    GateGradient<:AbstractMatrix,
}
    up_projection_gradient::UpProjectionGradient
    gate_gradient::GateGradient
end

"""Fresh LAYOUT-001 gradients for both inputs to one GRAPH-001 residual addition."""
struct ResidualBackwardResult{
    ResidualGradient<:AbstractMatrix,
    DownProjectionGradient<:AbstractMatrix,
}
    residual_stream_gradient::ResidualGradient
    down_projection_gradient::DownProjectionGradient
end

"""Fresh loss and stored softmax probability for matching reverse evaluation."""
struct SoftmaxCrossEntropyForwardResult{
    Loss<:AbstractArray{Float32,0},
    SoftmaxProbability<:AbstractMatrix,
}
    loss::Loss
    softmax_probability::SoftmaxProbability
end
