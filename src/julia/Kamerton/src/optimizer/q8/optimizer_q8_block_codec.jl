_decode_q8_block(kind::Symbol, codes::AbstractVector{UInt8}, scale::Float32) =
    _decode_q8_block!(Vector{Float32}(undef, length(codes)), kind, codes, scale)

"""Decode one validated q8 block into a caller-owned buffer of the same extent."""
function _decode_q8_block!(
    output::AbstractVector{Float32},
    kind::Symbol,
    codes::AbstractVector{UInt8},
    scale::Float32,
)
    1 <= length(codes) <= _OPTIMIZER_Q8_BLOCK_SIZE || throw(
        OptimizerError(
            :state_representation_mismatch,
            "q8 block extent is outside [1,256]",
        ),
    )
    length(output) == length(codes) || throw(
        OptimizerError(:state_representation_mismatch, "q8 decode buffer extent differs"),
    )
    _validate_q8_block(kind, codes, scale)
    codebook = kind === :first ? _q8_codebooks()[1] : _q8_codebooks()[2]
    for index in eachindex(output, codes)
        output[index] = Float32(scale * codebook[Int(codes[index])+1])
        isfinite(output[index]) ||
            throw(OptimizerError(:nonfinite_state, "q8 decode produced a nonfinite value"))
    end
    return output
end

function _encode_q8_block(kind::Symbol, values::AbstractVector{Float32})
    codes = Vector{UInt8}(undef, length(values))
    scale = _encode_q8_block!(codes, kind, values)
    return codes, scale
end

"""Encode one logical block into caller-owned codes and return its absmax scale."""
function _encode_q8_block!(
    codes::AbstractVector{UInt8},
    kind::Symbol,
    values::AbstractVector{Float32},
)
    _require_q8_logical_values(kind, values)
    length(codes) == length(values) || throw(
        OptimizerError(:state_representation_mismatch, "q8 encode buffer extent differs"),
    )
    maximum_bits = UInt32(0)
    for value in values
        maximum_bits = max(maximum_bits, reinterpret(UInt32, value) & 0x7fffffff)
    end
    zero_code = kind === :first ? _SIGNED_ZERO_CODE : _UNSIGNED_ZERO_CODE
    maximum_bits == 0 && (fill!(codes, zero_code); return 0.0f0)
    scale = reinterpret(Float32, maximum_bits)
    codebook = kind === :first ? _q8_codebooks()[1] : _q8_codebooks()[2]
    for index in eachindex(codes, values)
        value_bits = reinterpret(UInt32, values[index])
        if kind === :first && (value_bits & 0x7fffffff) == 0
            codes[index] = _SIGNED_ZERO_CODE
        else
            codes[index] = _nearest_q8_code(Float32(values[index] / scale), codebook)
        end
    end
    return scale
end

"""
The first code at minimum binary64 distance from `value` in a strictly ascending table.

Only the lower bound (first entry not below `value`) and its predecessor can hold that
minimum: rounding a binary64 difference is monotone, and the authenticated tables' adjacent
gaps exceed binary64 rounding at the |value| <= 1 inputs that encoding produces. A tie keeps
the lower code, as the full ascending scan does.
"""
function _nearest_q8_code(value::Float32, codebook)
    length(codebook) == 256 || throw(
        OptimizerError(
            :q8_codebook_authentication_failed,
            "q8 codebook must contain every unsigned-byte code",
        ),
    )
    lower_bound = 1
    upper_bound = 257
    while lower_bound < upper_bound
        middle = (lower_bound + upper_bound) >>> 1
        if codebook[middle] < value
            lower_bound = middle + 1
        else
            upper_bound = middle
        end
    end
    lower_bound == 1 && return UInt8(0)
    lower_bound == 257 && return UInt8(255)
    target = Float64(value)
    below = abs(Float64(codebook[lower_bound-1]) - target)
    above = abs(Float64(codebook[lower_bound]) - target)
    return UInt8(above < below ? lower_bound - 1 : lower_bound - 2)
end

function _validate_q8_block(kind::Symbol, codes, scale::Float32)
    kind in (:first, :second) ||
        throw(OptimizerError(:state_representation_mismatch, "q8 moment kind is invalid"))
    _require_canonical_q8_scale(scale)
    zero_code = kind === :first ? _SIGNED_ZERO_CODE : _UNSIGNED_ZERO_CODE
    if scale == 0.0f0
        all(==(zero_code), codes) || throw(
            OptimizerError(
                :state_representation_mismatch,
                "zero-scale q8 block does not use canonical positive-zero codes",
            ),
        )
    else
        endpoint =
            kind === :first ? any(code -> code in (UInt8(0), UInt8(255)), codes) :
            any(==(UInt8(255)), codes)
        endpoint || throw(
            OptimizerError(
                :state_representation_mismatch,
                "nonzero q8 block has no required endpoint code",
            ),
        )
    end
    return nothing
end

function _q8_storage(kind::Symbol, codes::Vector{UInt8}, scales::Vector{Float32})
    return BlockwiseQ8MomentStorage(
        kind,
        String(copy(codes)),
        _float32_storage(scales),
        Val(:owned),
    )
end

function _require_q8_logical_values(kind, values)
    1 <= length(values) <= _OPTIMIZER_Q8_BLOCK_SIZE || throw(
        OptimizerError(
            :state_representation_mismatch,
            "q8 block extent is outside [1,256]",
        ),
    )
    return _require_moment_numeric_domain(
        kind,
        values,
        "q8 logical moment",
        "uncentered second moment cannot be negative",
    )
end

function _require_canonical_q8_scale(scale)
    isfinite(scale) && scale >= 0.0f0 && !(scale == 0.0f0 && signbit(scale)) ||
        throw(OptimizerError(:state_representation_mismatch, "q8 scale is not canonical"))
    return nothing
end
