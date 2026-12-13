function _tolerance_q8_binding_metadata(value, moment, shape)
    q8 = _tolerance_closed_object(
        value,
        (
            "kind",
            "shape",
            "blocks",
            "per_coordinate_absolute_limits",
            "absolute_limit",
            "code_distance_is_diagnostic_only",
            "scale_distance_is_diagnostic_only",
            "physical_reason_id",
        ),
        "q8 floor",
    )
    kind = moment.moment_kind === :first ? "signed_first_moment" : "unsigned_second_moment"
    q8["kind"] == kind &&
    Tuple(q8["shape"]) == shape &&
    q8["code_distance_is_diagnostic_only"] === true &&
    q8["scale_distance_is_diagnostic_only"] === true &&
    q8["physical_reason_id"] == "q8_data_dependent_reconstruction" || throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "q8 floor kind, shape or diagnostic policy differs",
        ),
    )
    return q8
end

function _tolerance_q8_reachable_scales(scale)
    reachable = Tuple(
        value for value in (prevfloat(scale), scale, nextfloat(scale)) if
        isfinite(value) && value >= 0.0f0
    )
    return reachable
end

function _tolerance_q8_block_metadata(value, index, scales, decoded)
    block = _tolerance_closed_object(
        value,
        (
            "block_number",
            "start_flat_index",
            "stop_flat_index",
            "golden_scale_bits",
            "reachable_scale_bits",
            "per_coordinate_absolute_limits",
            "absolute_limit",
            "physical_reason_id",
        ),
        "q8 block floor",
    )
    start, stop = (index-1)*_OPTIMIZER_Q8_BLOCK_SIZE,
    min(index*_OPTIMIZER_Q8_BLOCK_SIZE, length(decoded))
    scale = scales[index]
    reachable = _tolerance_q8_reachable_scales(scale)
    _tolerance_count(block["block_number"], "q8 block number") == index-1 &&
    _tolerance_count(block["start_flat_index"], "q8 block start") == start &&
    _tolerance_count(block["stop_flat_index"], "q8 block stop") == stop &&
    block["golden_scale_bits"] == reinterpret(UInt32, scale) &&
    Tuple(block["reachable_scale_bits"]) ==
    Tuple(reinterpret(UInt32, value) for value in reachable) &&
    block["physical_reason_id"] == "q8_data_dependent_reconstruction" || throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "q8 block metadata differs from golden encoding",
        ),
    )
    return block, start, stop, reachable
end

function _tolerance_q8_block_floor_limits(decoded, start, stop, reachable, magnitudes)
    limits = Float64[]
    for flat = (start+1):stop
        magnitude = abs(decoded[flat])
        limit = maximum(
            Float64(value)*_tolerance_q8_adjacent_spacing(
                magnitudes,
                value == 0.0f0 ? 0.0 : magnitude/Float64(value),
            ) for value in reachable
        )
        push!(limits, limit)
    end
    return limits
end

function _tolerance_floor_coordinates(value, shape::Tuple)
    result = Float64[]
    function capture(node, axis::Int)
        if axis > length(shape)
            number = _tolerance_nonnegative(node, "coordinate floor")
            number == 0.0 &&
                signbit(number) &&
                throw(
                    DiagnosticError(
                        :invalid_tolerance_evidence,
                        "coordinate floor must use positive zero",
                    ),
                )
            push!(result, number)
        else
            node isa Vector && length(node) == shape[axis] || throw(
                DiagnosticError(
                    :invalid_tolerance_evidence,
                    "coordinate floor shape differs",
                ),
            )
            foreach(child -> capture(child, axis+1), node)
        end
    end
    capture(value, 1)
    return result
end

_tolerance_same_bits(left::Vector{Float64}, right::Vector{Float64}) =
    length(left) == length(right) && reinterpret(UInt64, left) == reinterpret(UInt64, right)

function _tolerance_moment_values(moment::Binary32MomentStorage)
    return Float64.(binary32_values(moment))
end

function _tolerance_moment_values(moment::BlockwiseQ8MomentStorage)
    codes, scales = q8_codes(moment), q8_scales(moment)
    values = Float64[]
    for block in eachindex(scales)
        start, stop = (block-1)*_OPTIMIZER_Q8_BLOCK_SIZE+1,
        min(block*_OPTIMIZER_Q8_BLOCK_SIZE, length(codes))
        append!(
            values,
            Float64.(
                _decode_q8_block(
                    moment.moment_kind,
                    @view(codes[start:stop]),
                    scales[block],
                ),
            ),
        )
    end
    return values
end

function _tolerance_q8_adjacent_spacing(magnitudes::Vector{Float64}, value::Float64)
    insertion = searchsortedfirst(magnitudes, value)
    insertion == 1 && return magnitudes[2]-magnitudes[1]
    insertion > length(magnitudes) && return magnitudes[end]-magnitudes[end-1]
    magnitudes[insertion] == value &&
        insertion < length(magnitudes) &&
        return max(
            magnitudes[insertion]-magnitudes[insertion-1],
            magnitudes[insertion+1]-magnitudes[insertion],
        )
    return magnitudes[insertion]-magnitudes[insertion-1]
end

"""Bind the retained data-dependent floor to its authenticated golden q8 encoding, never the candidate."""
function _tolerance_validate_q8_binding(
    value,
    moment::BlockwiseQ8MomentStorage,
    shape::Tuple,
)
    q8 = _tolerance_q8_binding_metadata(value, moment, shape)
    scales = q8_scales(moment)
    decoded = _tolerance_moment_values(moment)
    codebook =
        moment.moment_kind === :first ? _signed_q8_codebook() : _unsigned_q8_codebook()
    magnitudes = sort!(unique(abs.(Float64.(collect(codebook)))))
    length(q8["blocks"]) == length(scales) ||
        throw(DiagnosticError(:invalid_tolerance_evidence, "q8 block count differs"))
    all_limits = Float64[]
    for (index, value) in enumerate(q8["blocks"])
        block, start, stop, reachable =
            _tolerance_q8_block_metadata(value, index, scales, decoded)
        limits =
            _tolerance_q8_block_floor_limits(decoded, start, stop, reachable, magnitudes)
        retained = _tolerance_floor_coordinates(
            block["per_coordinate_absolute_limits"],
            (stop-start,),
        )
        _tolerance_same_bits(limits, retained) &&
        reinterpret(UInt64, Float64(block["absolute_limit"])) ==
        reinterpret(UInt64, _tolerance_upper_norm(limits)) || throw(
            DiagnosticError(
                :invalid_tolerance_evidence,
                "q8 block floor differs from golden reconstruction",
            ),
        )
        append!(all_limits, limits)
    end
    retained = _tolerance_floor_coordinates(q8["per_coordinate_absolute_limits"], shape)
    _tolerance_same_bits(all_limits, retained) &&
    reinterpret(UInt64, Float64(q8["absolute_limit"])) ==
    reinterpret(UInt64, _tolerance_upper_norm(all_limits)) || throw(
        DiagnosticError(
            :invalid_tolerance_evidence,
            "q8 moment floor differs from golden reconstruction",
        ),
    )
    return all_limits
end
