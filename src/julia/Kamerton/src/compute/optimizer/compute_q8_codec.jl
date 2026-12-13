"""
Generic `AbstractArray` exact whole-array 8-bit codec (branchless 8-round binary
search over 256 codebook entries).

Every operation runs purely on generic whole arrays (`Array` and `TracedRArray`)
with zero scalar loops and zero backend-specific type hardcoding.
"""

"""Decode blockwise 8-bit codes and FP32 scales back to FP32 logical moments."""
function compute_q8_decode(
    codes::AbstractVector,
    scales::AbstractVector,
    codebook::AbstractVector,
    block_size::Int = _OPTIMIZER_Q8_BLOCK_SIZE,
)
    expanded_scales = repeat(scales; inner = (block_size,))[1:length(codes)]
    codebook_indices = compute_cast(Int64, codes) .+ Int64(1)
    return compute_cast(Float32, expanded_scales .* codebook[codebook_indices])
end

function _compute_q8_nonzero(values::AbstractArray)
    return Float64(0.0) .< abs.(compute_cast(Float64, values))
end

"""Validate canonical OPT-STATE-001 blockwise 8-bit storage using whole-array ops."""
function compute_q8_storage_valid(
    codes::AbstractVector,
    scales::AbstractVector,
    signed::Bool,
    block_size::Int = _OPTIMIZER_Q8_BLOCK_SIZE,
)
    # OPT-STATE-001: changing 127/0 changes which zero-scale block encodings are canonical.
    # Unsigned code 0 is a positive table entry at nonzero scale, not numerical zero.
    zero_code = signed ? UInt8(127) : UInt8(0)
    padding_count = mod(-length(codes), block_size)
    padded_codes = padding_count == 0 ? codes : vcat(codes, fill(zero_code, padding_count))
    blocks = reshape(padded_codes, (block_size, :))
    zero_blocks = vec(all(blocks .== zero_code; dims = 1))
    # OPT-STATE-001: nonzero-scale blocks reach signed endpoint 0/255 or unsigned 255.
    # Changing these endpoints changes canonical block acceptance, not hardware tuning.
    endpoint_blocks =
        signed ? vec(any((blocks .== UInt8(0)) .| (blocks .== UInt8(255)); dims = 1)) :
        vec(any(blocks .== UInt8(255); dims = 1))
    scales_nonzero = _compute_q8_nonzero(scales)
    scales_valid = isfinite.(scales) .& .!signbit.(scales)
    canonical_blocks = ifelse.(scales_nonzero, endpoint_blocks, zero_blocks)
    return all(scales_valid .& canonical_blocks)
end

"""Compute per-block maximum absolute value scales in `Float32`."""
function compute_q8_block_scales(
    values::AbstractVector,
    block_size::Int = _OPTIMIZER_Q8_BLOCK_SIZE,
)
    padding_count = mod(-length(values), block_size)
    padded = padding_count == 0 ? values : vcat(values, fill(0.0f0, padding_count))
    blocks = reshape(padded, (block_size, :))
    # `vec` alone exposes a reshape view from the compiled route. Materialize the
    # one-dimensional result so a continuation has the same concrete argument
    # shape as the state that compiled the route.
    return copy(vec(maximum(abs.(blocks); dims = 1)))
end

"""
Branchless 8-round binary search over the 256-entry codebook.

Selects the code minimizing `abs(codebook[code] - normalized)` in `Float64`,
breaking exact ties toward the lower code (OPT-STATE-001 contract).
"""
function compute_q8_nearest_codes(normalized::AbstractVector, codebook::AbstractVector)
    target = compute_cast(Float64, normalized)
    # OPT-STATE-001 search range is code 0 through 255; narrowing it omits contract entries.
    lower_bound = compute_cast(UInt16, zero(normalized))
    upper_bound = lower_bound .+ UInt16(255)
    # Derived: eight binary-search rounds cover 256 entries; fewer may leave a code unresolved.
    for _ = 1:8
        middle = (lower_bound .+ upper_bound) .÷ UInt16(2)
        middle_indices = compute_cast(Int64, middle) .+ Int64(1)
        middle_values = compute_cast(Float64, codebook[middle_indices])
        move_right = middle_values .< target
        lower_bound = ifelse.(move_right, middle .+ UInt16(1), lower_bound)
        upper_bound = ifelse.(move_right, upper_bound, middle)
    end
    lower_code = ifelse.(lower_bound .== UInt16(0), UInt16(0), lower_bound .- UInt16(1))
    upper_values =
        compute_cast(Float64, codebook[compute_cast(Int64, lower_bound) .+ Int64(1)])
    lower_values =
        compute_cast(Float64, codebook[compute_cast(Int64, lower_code) .+ Int64(1)])
    upper_distance = abs.(upper_values .- target)
    lower_distance = abs.(lower_values .- target)
    selected = ifelse.(upper_distance .< lower_distance, lower_bound, lower_code)
    return compute_cast(UInt8, selected)
end

"""Encode FP32 logical moments into canonical blockwise 8-bit `(codes, scales)`."""
function compute_q8_encode(
    logical_moment::AbstractVector,
    codebook::AbstractVector,
    signed::Bool,
    block_size::Int = _OPTIMIZER_Q8_BLOCK_SIZE,
)
    # scale = max(abs(moment)); code minimizes distance(moment/scale, codebook), lower code on ties.
    # A scale of exactly +0 handles all-zero blocks without division by zero.
    candidate_scales = compute_q8_block_scales(logical_moment, block_size)
    expanded_scales =
        repeat(candidate_scales; inner = (block_size,))[1:length(logical_moment)]
    scales_nonzero = _compute_q8_nonzero(expanded_scales)
    safe_scales = ifelse.(scales_nonzero, expanded_scales, 1.0f0)
    normalized = compute_cast(Float32, logical_moment ./ safe_scales)
    candidate_codes = compute_q8_nearest_codes(normalized, codebook)
    # OPT-STATE-001 zero-scale codes: changing 127/0 changes stored all-zero-block bytes.
    # Unsigned code 0 is a positive table entry at nonzero scale, not numerical zero.
    zero_code = signed ? UInt8(127) : UInt8(0)
    candidate_codes = ifelse.(scales_nonzero, candidate_codes, zero_code)
    return candidate_codes, candidate_scales
end

"""Select updated Q8 blocks where any element in the block is active (unfrozen)."""
function compute_q8_select_blocks(
    active_mask::AbstractVector,
    original_codes::AbstractVector,
    original_scales::AbstractVector,
    candidate_codes::AbstractVector,
    candidate_scales::AbstractVector,
    block_size::Int = _OPTIMIZER_Q8_BLOCK_SIZE,
)
    padding_count = mod(-length(active_mask), block_size)
    padded_mask =
        padding_count == 0 ? active_mask : vcat(active_mask, fill(false, padding_count))
    touched_blocks = copy(vec(any(reshape(padded_mask, (block_size, :)); dims = 1)))
    touched_elements =
        repeat(touched_blocks; inner = (block_size,))[1:length(original_codes)]
    return ifelse.(touched_elements, candidate_codes, original_codes),
    ifelse.(touched_blocks, candidate_scales, original_scales)
end

function _compute_q8_param_step(
    parameters::AbstractVector,
    gradients::AbstractVector,
    moment,
    first_bp::AbstractVector,
    second_bp::AbstractVector,
    active_mask::AbstractVector,
    codebooks,
    hyper,
    decay_multiplier::Float32;
    check_cohorts::Bool = true,
)
    m1_arr = compute_q8_decode(moment.first_codes, moment.first_scales, codebooks.signed)
    m2_arr =
        compute_q8_decode(moment.second_codes, moment.second_scales, codebooks.unsigned)
    step = compute_adamw_update(
        parameters,
        gradients,
        m1_arr,
        m2_arr,
        first_bp,
        second_bp,
        active_mask;
        beta_one = hyper.beta_one,
        beta_two = hyper.beta_two,
        learning_rate = hyper.learning_rate,
        optimizer_epsilon = hyper.optimizer_epsilon,
        decay_multiplier,
        check_cohorts,
    )
    c1_cand, s1_cand = compute_q8_encode(step.first_moments, codebooks.signed, true)
    c2_cand, s2_cand = compute_q8_encode(step.second_moments, codebooks.unsigned, false)
    c1_n, s1_n = compute_q8_select_blocks(
        active_mask,
        moment.first_codes,
        moment.first_scales,
        c1_cand,
        s1_cand,
    )
    c2_n, s2_n = compute_q8_select_blocks(
        active_mask,
        moment.second_codes,
        moment.second_scales,
        c2_cand,
        s2_cand,
    )
    return step.parameters, ComputeQ8Moments(c1_n, s1_n, c2_n, s2_n), step.all_finite
end
