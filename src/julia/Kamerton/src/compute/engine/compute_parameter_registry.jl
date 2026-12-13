"""
Convert a `ParameterRegistry` into `ComputeModelParameters` of host `Float32` arrays
and convert `ComputeModelParameters` gradients back into `TensorRecord`s.
"""
function compute_parameters_from_registry(
    model::ModelConfiguration,
    registry::AbstractParameterRegistry,
)
    by_name = Dict(
        parameter_registry_descriptor(entry).name.canonical_name => entry for
        entry in registry
    )
    function load_mat(name::String)
        entry = by_name[name]
        dims = Int.(parameter_registry_descriptor(entry).shape.dimensions)
        return matrix_from_row_major(parameter_values(entry), dims[1], dims[2])
    end
    function load_vec(name::String)
        return Vector{Float32}(parameter_values(by_name[name]))
    end
    blocks = Tuple(
        let prefix = _block_prefix(block_number)
            ComputeBlockParameters(
                load_vec(prefix * "normalization_scale"),
                load_mat(prefix * "up_projection.weight"),
                load_mat(prefix * "gate_projection.weight"),
                load_mat(prefix * "down_projection.weight"),
            )
        end for block_number = 0:(Int(model.block_count)-1)
    )
    bias = model.output_bias ? load_vec("output_projection.bias") : nothing
    return ComputeModelParameters(
        load_mat("input_projection.weight"),
        blocks,
        load_vec("final_normalization.normalization_scale"),
        load_mat("output_projection.weight"),
        bias,
    )
end

function compute_gradient_records(model::ModelConfiguration, grads::ComputeModelParameters)
    records = TensorRecord[]
    function push_rec!(name::String, shape, flat::Vector{Float32})
        push!(
            records,
            TensorRecord(;
                name,
                dtype = FP32,
                shape,
                payload = collect(reinterpret(UInt8, flat)),
            ),
        )
    end
    push_mat!(name::String, mat::AbstractMatrix{Float32}) = push_rec!(
        name,
        (UInt64(size(mat, 1)), UInt64(size(mat, 2))),
        row_major_from_matrix(mat),
    )
    push_vec!(name::String, vec_vals::AbstractVector{Float32}) =
        push_rec!(name, (UInt64(length(vec_vals)),), Vector{Float32}(vec_vals))
    push_mat!("input_projection.weight", grads.input_weight)
    for (idx, blk) in enumerate(grads.blocks)
        prefix = _block_prefix(idx - 1)
        push_vec!(prefix * "normalization_scale", blk.normalization_scale)
        push_mat!(prefix * "up_projection.weight", blk.up_weight)
        push_mat!(prefix * "gate_projection.weight", blk.gate_weight)
        push_mat!(prefix * "down_projection.weight", blk.down_weight)
    end
    push_vec!("final_normalization.normalization_scale", grads.final_scale)
    push_mat!("output_projection.weight", grads.output_weight)
    grads.output_bias === nothing || push_vec!("output_projection.bias", grads.output_bias)
    return Tuple(records)
end
