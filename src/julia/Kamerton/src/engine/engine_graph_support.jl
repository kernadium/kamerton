function _require_batch_identity(value)
    value isa AbstractString ||
        throw(EngineError(:invalid_batch_identity, "batch identity must be a string"))
    identity = String(value)
    1 <= ncodeunits(identity) <= 128 && isascii(identity) || throw(
        EngineError(
            :invalid_batch_identity,
            "batch identity must be nonempty bounded ASCII",
        ),
    )
    isletter(identity[1]) ||
        isdigit(identity[1]) ||
        throw(
            EngineError(
                :invalid_batch_identity,
                "batch identity must begin with an ASCII alphanumeric character",
            ),
        )
    all(
        character ->
            isletter(character) || isdigit(character) || character in ('.', '_', ':', '-'),
        identity,
    ) || throw(
        EngineError(
            :invalid_batch_identity,
            "batch identity contains a character outside its closed grammar",
        ),
    )
    return identity
end

function _native_dimensions(dimensions::NTuple{Rank,UInt64}, role::String) where {Rank}
    return ntuple(Rank) do axis
        dimensions[axis] <= UInt64(typemax(Int)) || throw(
            OperatorError(:extent_overflow, "$role dimension exceeds this Julia process"),
        )
        Int(dimensions[axis])
    end
end

function _copy_source_to_compute_tensor(
    source::TensorView{Float32,Rank},
    ::Type{Storage},
    role::String,
) where {Rank,Storage<:Union{Float32,BFloat16}}
    _require_tensor_view_storage_current(source)
    _checked_process_extent(
        source.shape_dimensions,
        source.strides_elements,
        source.storage_offset_elements,
        OperatorError(:extent_overflow, "$role storage address exceeds this Julia process"),
    )
    tensor = _allocate_canonical_tensor(
        Storage,
        _native_dimensions(source.shape_dimensions, role),
        role,
    )
    values = (
        _read_prevalidated_tensor_element(source, Tuple(index)...) for
        index in _tensor_row_major_indices(source)
    )
    return _copy_compute_values!(tensor, values)
end

"""Copy authenticated FP32 values in row-major order through one compute store."""
function _copy_compute_values!(
    tensor::TensorView{Storage,Rank,OwnedMemoryTensorStorageIdentity{Storage}},
    values,
) where {Rank,Storage<:Union{Float32,BFloat16}}
    # y[index] = round_to_compute_dtype(x[index]); NUMERICS-001 / GRAPH-001.
    # Both callers authenticate extent and ownership before this shared store loop.
    for (index, value) in zip(_tensor_row_major_indices(tensor), values)
        _write_prevalidated_owned_tensor_element!(
            tensor,
            _store_kernel_value(Storage, value),
            Tuple(index)...,
        )
    end
    return tensor
end

function _block_prefix(block_number::Int)
    return "blocks." * lpad(string(block_number), 8, '0') * "."
end

"""Pre-quantized prediction weights retained once per loaded CPU prediction owner."""
struct _ComputePredictionBlockWeights{W<:AbstractMatrix}
    normalization_scale::Vector{Float32}
    up_weight::W
    gate_weight::W
    down_weight::W
end

struct _ComputePredictionWeights{W<:AbstractMatrix,Blocks<:Tuple}
    input_weight::W
    blocks::Blocks
    final_scale::Vector{Float32}
    output_weight::W
    output_bias::Union{Nothing,Vector{Float32}}
end

"""Fixed-size reusable scratch buffers owned privately by one CPU prediction owner."""
struct _ComputePredictionWorkspace{T<:_COMPUTE_SCALAR}
    compute_input::Matrix{T}
    residual_first::Matrix{T}
    residual_second::Matrix{T}
    normalized::Matrix{T}
    up_projection::Matrix{T}
    gate_projection::Matrix{T}
    gated_activation::Matrix{T}
    down_projection::Matrix{T}
    model_acc::Matrix{Float32}
    intermediate_acc::Matrix{Float32}
    output_acc::Matrix{Float32}
    row_scratch::Matrix{Float32}
    input_widen::Matrix{Float32}
end

function _compute_prediction_weight_matrix(
    ::Type{T},
    ::Type{W},
    weight_f32::Matrix{Float32},
) where {T<:_COMPUTE_SCALAR,W<:_COMPUTE_SCALAR}
    if W === Core.BFloat16
        return compute_cast(Core.BFloat16, weight_f32)::Matrix{W}
    end
    T === Float32 && return Matrix{Float32}(weight_f32)::Matrix{W}
    return compute_cast(Float32, compute_cast(Core.BFloat16, weight_f32))::Matrix{W}
end

function _compute_prediction_weights(
    ::Type{T},
    ::Type{W},
    host_params,
) where {T<:_COMPUTE_SCALAR,W<:_COMPUTE_SCALAR}
    quant_vec(v::AbstractVector) = Vector{Float32}(compute_param_quantize_f32(T, v))
    quant_mat(m::Matrix{Float32}) = _compute_prediction_weight_matrix(T, W, m)
    blocks = map(host_params.blocks) do blk
        _ComputePredictionBlockWeights{Matrix{W}}(
            quant_vec(blk.normalization_scale),
            quant_mat(blk.up_weight),
            quant_mat(blk.gate_weight),
            quant_mat(blk.down_weight),
        )
    end
    raw_bias = host_params.output_bias
    bias = raw_bias === nothing ? nothing : quant_vec(raw_bias)
    return _ComputePredictionWeights{Matrix{W},typeof(blocks)}(
        quant_mat(host_params.input_weight),
        blocks,
        quant_vec(host_params.final_scale),
        quant_mat(host_params.output_weight),
        bias,
    )
end

function _compute_prediction_workspace(
    model::ModelConfiguration,
    workload::WorkloadConfiguration,
    ::Type{T},
    needs_widen::Bool,
) where {T<:_COMPUTE_SCALAR}
    batch, in_w, mod_w, mid_w, out_w = _native_dimensions(
        (
            workload.batch_size,
            model.input_width,
            model.model_width,
            model.intermediate_width,
            model.output_width,
        ),
        "compute prediction workspace",
    )
    in_widen =
        needs_widen ? Matrix{Float32}(undef, batch, in_w) : Matrix{Float32}(undef, 0, 0)
    return _ComputePredictionWorkspace{T}(
        Matrix{T}(undef, batch, in_w),
        Matrix{T}(undef, batch, mod_w),
        Matrix{T}(undef, batch, mod_w),
        Matrix{T}(undef, batch, mod_w),
        Matrix{T}(undef, batch, mid_w),
        Matrix{T}(undef, batch, mid_w),
        Matrix{T}(undef, batch, mid_w),
        Matrix{T}(undef, batch, mod_w),
        Matrix{Float32}(undef, batch, mod_w),
        Matrix{Float32}(undef, batch, mid_w),
        Matrix{Float32}(undef, batch, out_w),
        Matrix{Float32}(undef, batch, 1),
        in_widen,
    )
end

@inline function _compute_workspace_cast_f32!(
    dst::Matrix{Float32},
    src::Matrix{T},
) where {T}
    @inbounds for idx in eachindex(dst, src)
        dst[idx] = compute_cast_scalar(Float32, src[idx])
    end
    return dst
end

@inline function _compute_workspace_cast_store!(
    dst::Matrix{T},
    src::Matrix{Float32},
) where {T<:_COMPUTE_SCALAR}
    @inbounds for idx in eachindex(dst, src)
        dst[idx] = compute_cast_scalar(T, src[idx])
    end
    return dst
end

function _compute_workspace_project_f32!(
    backend::AbstractComputeBackend,
    acc::Matrix{Float32},
    input::Matrix{T},
    weight::Matrix{T},
    ::Matrix{Float32},
) where {T<:_COMPUTE_SCALAR}
    return backend_gemm_f32_nt!(backend, acc, input, weight)
end

function _compute_workspace_project_f32!(
    backend::AbstractComputeBackend,
    acc::Matrix{Float32},
    input::Matrix{Core.BFloat16},
    weight::Matrix{Float32},
    widen_scratch::Matrix{Float32},
)
    _compute_workspace_cast_f32!(widen_scratch, input)
    return backend_gemm_f32_nt!(backend, acc, widen_scratch, weight)
end

function _compute_workspace_rms_norm!(
    dst::Matrix{T},
    xf::Matrix{Float32},
    row_scratch::Matrix{Float32},
    residual::Matrix{T},
    scale_q::Vector{Float32},
    rms_epsilon::Float32,
) where {T<:_COMPUTE_SCALAR}
    _compute_workspace_cast_f32!(xf, residual)
    sum!(abs2, row_scratch, xf)
    width = Float32(size(xf, 2))
    @inbounds for row in axes(xf, 1)
        row_scratch[row, 1] = inv(sqrt(row_scratch[row, 1] / width + rms_epsilon))
    end
    @inbounds for col in axes(xf, 2)
        scale = scale_q[col]
        for row in axes(xf, 1)
            dst[row, col] =
                compute_cast_scalar(T, (xf[row, col] * row_scratch[row, 1]) * scale)
        end
    end
    return dst
end

function _compute_workspace_swiglu!(
    dst::Matrix{T},
    up::Matrix{T},
    gate::Matrix{T},
) where {T<:_COMPUTE_SCALAR}
    @inbounds for idx in eachindex(dst, up, gate)
        uf = compute_cast_scalar(Float32, up[idx])
        gf = compute_cast_scalar(Float32, gate[idx])
        exp_neg_abs = exp(-abs(gf))
        sig = gf >= 0.0f0 ? inv(1.0f0 + exp_neg_abs) : exp_neg_abs / (1.0f0 + exp_neg_abs)
        dst[idx] = compute_cast_scalar(T, uf * (gf * sig))
    end
    return dst
end

function _compute_workspace_residual!(
    dst::Matrix{T},
    stream::Matrix{T},
    delta::Matrix{T},
) where {T<:_COMPUTE_SCALAR}
    @inbounds for idx in eachindex(dst, stream, delta)
        dst[idx] = compute_cast_scalar(
            T,
            compute_cast_scalar(Float32, stream[idx]) +
            compute_cast_scalar(Float32, delta[idx]),
        )
    end
    return dst
end

function _compute_workspace_block!(
    backend::AbstractComputeBackend,
    destination::Matrix{T},
    residual::Matrix{T},
    blk::_ComputePredictionBlockWeights,
    ws::_ComputePredictionWorkspace{T},
    rms_epsilon::Float32,
) where {T<:_COMPUTE_SCALAR}
    _compute_workspace_rms_norm!(
        ws.normalized,
        ws.model_acc,
        ws.row_scratch,
        residual,
        blk.normalization_scale,
        rms_epsilon,
    )
    _compute_workspace_project_f32!(
        backend,
        ws.intermediate_acc,
        ws.normalized,
        blk.up_weight,
        ws.model_acc,
    )
    _compute_workspace_cast_store!(ws.up_projection, ws.intermediate_acc)
    _compute_workspace_project_f32!(
        backend,
        ws.intermediate_acc,
        ws.normalized,
        blk.gate_weight,
        ws.model_acc,
    )
    _compute_workspace_cast_store!(ws.gate_projection, ws.intermediate_acc)
    _compute_workspace_swiglu!(ws.gated_activation, ws.up_projection, ws.gate_projection)
    _compute_workspace_project_f32!(
        backend,
        ws.model_acc,
        ws.gated_activation,
        blk.down_weight,
        ws.intermediate_acc,
    )
    _compute_workspace_cast_store!(ws.down_projection, ws.model_acc)
    return _compute_workspace_residual!(destination, residual, ws.down_projection)
end

function _compute_workspace_forward!(
    backend::AbstractComputeBackend,
    weights::_ComputePredictionWeights,
    ws::_ComputePredictionWorkspace{T},
    rms_epsilon::Float32,
) where {T<:_COMPUTE_SCALAR}
    _compute_workspace_project_f32!(
        backend,
        ws.model_acc,
        ws.compute_input,
        weights.input_weight,
        ws.input_widen,
    )
    residual = _compute_workspace_cast_store!(ws.residual_first, ws.model_acc)
    for blk in weights.blocks
        destination =
            residual === ws.residual_first ? ws.residual_second : ws.residual_first
        residual =
            _compute_workspace_block!(backend, destination, residual, blk, ws, rms_epsilon)
    end
    _compute_workspace_rms_norm!(
        ws.normalized,
        ws.model_acc,
        ws.row_scratch,
        residual,
        weights.final_scale,
        rms_epsilon,
    )
    _compute_workspace_project_f32!(
        backend,
        ws.output_acc,
        ws.normalized,
        weights.output_weight,
        ws.model_acc,
    )
    output = Matrix{T}(undef, size(ws.output_acc)...)
    bias = weights.output_bias
    if bias === nothing
        _compute_workspace_cast_store!(output, ws.output_acc)
    else
        @inbounds for col in axes(output, 2)
            b = bias[col]
            for row in axes(output, 1)
                output[row, col] = compute_cast_scalar(T, ws.output_acc[row, col] + b)
            end
        end
    end
    return output
end
