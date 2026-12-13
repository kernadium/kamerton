function _layout_rank(value)
    value isa Integer && !(value isa Bool) && 0 <= value <= 8 || throw(
        TensorViewError(:rank_mismatch, "tensor rank must be an unsigned integer in [0,8]"),
    )
    return Int(value)
end

function _layout_unsigned(value, role::String; zero_allowed::Bool)
    value isa Integer && !(value isa Bool) ||
        throw(TensorViewError(:extent_overflow, "$role must be an unsigned 64-bit integer"))
    value < 0 && throw(TensorViewError(:extent_overflow, "$role cannot be negative"))
    value <= typemax(UInt64) ||
        throw(TensorViewError(:extent_overflow, "$role exceeds unsigned 64-bit arithmetic"))
    result = UInt64(value)
    zero_allowed ||
        result != 0 ||
        throw(TensorViewError(:zero_stride, "$role must be positive"))
    return result
end

function _checked_layout_add(left::UInt64, right::UInt64, role::String)
    right <= typemax(UInt64) - left || throw(
        TensorViewError(:extent_overflow, "$role overflows unsigned 64-bit arithmetic"),
    )
    return left + right
end

function _checked_layout_multiply(left::UInt64, right::UInt64, role::String)
    left == 0 ||
        right <= typemax(UInt64) ÷ left ||
        throw(
            TensorViewError(:extent_overflow, "$role overflows unsigned 64-bit arithmetic"),
        )
    return left * right
end

_layout_axis_tuple(values, rank::Int, role::String) =
    _layout_axis_tuple(values, Val(rank), role)

function _layout_axis_tuple(values, ::Val{Rank}, role::String) where {Rank}
    values isa Tuple ||
        values isa AbstractVector ||
        throw(TensorViewError(:rank_mismatch, "$role must be an immutable tuple or vector"))
    length(values) == Rank ||
        throw(TensorViewError(:rank_mismatch, "$role length must equal tensor rank"))
    axes = ntuple(Val(Rank)) do index
        value = values[index]
        value isa Integer && !(value isa Bool) && 0 <= value < Rank || throw(
            TensorViewError(
                :invalid_permutation,
                "$role must contain every zero-based logical axis exactly once",
            ),
        )
        UInt8(value)
    end
    length(unique(axes)) == Rank || throw(
        TensorViewError(
            :invalid_permutation,
            "$role must contain every zero-based logical axis exactly once",
        ),
    )
    return axes
end

"""A normalized LAYOUT-001 axis permutation and positive logical step vector."""
struct NormalizedLayoutTransform{Rank}
    source_axis_for_logical_axis::NTuple{Rank,UInt8}
    step_elements::NTuple{Rank,UInt64}

    function NormalizedLayoutTransform(source_axis_for_logical_axis, step_elements)
        source_axis_for_logical_axis isa Tuple ||
            source_axis_for_logical_axis isa AbstractVector ||
            throw(
                TensorViewError(
                    :rank_mismatch,
                    "transform source axes must be an immutable tuple or vector",
                ),
            )
        rank = _layout_rank(length(source_axis_for_logical_axis))
        step_elements isa Tuple ||
            step_elements isa AbstractVector ||
            throw(
                TensorViewError(
                    :rank_mismatch,
                    "transform steps must be an immutable tuple or vector",
                ),
            )
        length(step_elements) == rank || throw(
            TensorViewError(
                :rank_mismatch,
                "transform source-axis and step lengths must match",
            ),
        )
        source_axes =
            _layout_axis_tuple(source_axis_for_logical_axis, rank, "transform source axes")
        steps = ntuple(rank) do index
            step = step_elements[index]
            step isa Integer && !(step isa Bool) || throw(
                TensorViewError(
                    :extent_overflow,
                    "transform steps must be unsigned 64-bit integers",
                ),
            )
            step < 0 && throw(
                TensorViewError(:negative_stride, "transform steps cannot be negative"),
            )
            step == 0 && throw(
                TensorViewError(:zero_transform_step, "transform steps must be positive"),
            )
            step <= typemax(UInt64) || throw(
                TensorViewError(
                    :extent_overflow,
                    "transform step exceeds unsigned 64-bit arithmetic",
                ),
            )
            UInt64(step)
        end
        return new{rank}(source_axes, steps)
    end
end

function _identity_transform(rank::Int)
    axes = ntuple(index -> UInt8(index - 1), rank)
    return NormalizedLayoutTransform(axes, ntuple(_ -> UInt64(1), rank))
end

function _is_identity(transform::NormalizedLayoutTransform{Rank}) where {Rank}
    for axis = 1:Rank
        transform.source_axis_for_logical_axis[axis] == UInt8(axis - 1) || return false
        transform.step_elements[axis] == UInt64(1) || return false
    end
    return true
end

function _has_nonidentity_permutation(
    transform::NormalizedLayoutTransform{Rank},
) where {Rank}
    return any(
        axis -> transform.source_axis_for_logical_axis[axis] != UInt8(axis - 1),
        1:Rank,
    )
end
