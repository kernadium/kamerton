_traced_reactant_dtype_probe(dtype_input) =
    (Core.BFloat16.(dtype_input), Float32.(dtype_input))

function _traced_capability_matmul_probe(
    left::_REACTANT_TRACED_MATRIX{Storage},
    right::_REACTANT_TRACED_MATRIX{Storage},
) where {Storage<:_REACTANT_COMPUTE_STORAGE}
    wide_result = Float32.(left) * Float32.(right)
    result = _reactant_store_values(Storage, wide_result)
    all_finite =
        all(isfinite, left) & all(isfinite, right) & all(isfinite, wide_result) &
        all(isfinite, result)
    return result, all_finite
end

"""Execute the retained scalar cases through XLA, with explicit per-case rejection status."""
function _traced_reactant_capability_battery(
    log_inputs,
    numerators,
    denominators,
    sqrt_inputs,
    dtype_input,
)
    log_valid = isfinite.(log_inputs) .& (log_inputs .> 0.0f0)
    div_valid = isfinite.(numerators) .& isfinite.(denominators) .& (denominators .!= 0.0f0)
    sqrt_valid = isfinite.(sqrt_inputs) .& (sqrt_inputs .>= 0.0f0)
    logarithms = log.(ifelse.(log_valid, log_inputs, 1.0f0))
    quotients =
        ifelse.(div_valid, numerators, 0.0f0) ./ ifelse.(div_valid, denominators, 1.0f0)
    roots = sqrt.(ifelse.(sqrt_valid, sqrt_inputs, 0.0f0))
    bf16, fp32 = _traced_reactant_dtype_probe(dtype_input)
    environment =
        _reactant_subnormal_route_status(Float32, fp32) &
        _reactant_subnormal_route_status(Core.BFloat16, bf16)
    return logarithms,
    quotients,
    roots,
    log_valid,
    div_valid,
    sqrt_valid,
    bf16,
    fp32,
    environment .& isfinite.(dtype_input)
end
