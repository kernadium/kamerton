# Exact dyadic-square predicates ported from canonical diagnostics/norm2.py.
# BigInt is Julia Base; no external arithmetic runtime or ambient rounding change.
function _tolerance_dyadic(value::Float64)
    isfinite(value) ||
        throw(DiagnosticError(:invalid_tolerance_evidence, "dyadic input must be finite"))
    bits = reinterpret(UInt64, abs(value))
    exponent = Int((bits >> 52) & 0x7ff)
    fraction = bits & 0x000fffffffffffff
    return exponent == 0 ? (BigInt(fraction), -1074) :
           (BigInt(fraction | 0x0010000000000000), exponent - 1075)
end

function _tolerance_scaled_covers(
    left::BigInt,
    left_exponent::Int,
    right::BigInt,
    right_exponent::Int,
)
    return left_exponent >= right_exponent ?
           (left << (left_exponent - right_exponent)) >= right :
           left >= (right << (right_exponent - left_exponent))
end

function _tolerance_exact_squared_norm(values::AbstractVector{Float64})
    isempty(values) &&
        throw(DiagnosticError(:invalid_tolerance_evidence, "norm tensor must be nonempty"))
    total = BigInt(0)
    total_exponent = 0
    for value in values
        numerator, exponent = _tolerance_dyadic(value)
        numerator == 0 && continue
        exponent *= 2
        squared = numerator * numerator
        if total == 0
            total = squared
            total_exponent = exponent
        elseif exponent < total_exponent
            total = (total << (total_exponent - exponent)) + squared
            total_exponent = exponent
        else
            total += squared << (exponent - total_exponent)
        end
    end
    return total, total_exponent
end

function _tolerance_square_covers(candidate::Float64, exact)
    numerator, exponent = _tolerance_dyadic(candidate)
    return _tolerance_scaled_covers(numerator * numerator, 2 * exponent, exact[1], exact[2])
end

function _tolerance_upper_norm(values::AbstractVector{Float64})
    exact = _tolerance_exact_squared_norm(values)
    exact[1] == 0 && return 0.0
    # Search the monotone positive binary64 domain against exact dyadic squares.
    # This selects the directed-up result without a library-dependent norm reduction.
    lower = UInt64(0)
    upper = UInt64(0x7fefffffffffffff)
    _tolerance_square_covers(reinterpret(Float64, upper), exact) ||
        throw(DiagnosticError(:invalid_tolerance_evidence, "L2 norm must remain finite"))
    while lower < upper
        middle = lower + ((upper - lower) >> 1)
        if _tolerance_square_covers(reinterpret(Float64, middle), exact)
            upper = middle
        else
            lower = middle + UInt64(1)
        end
    end
    return reinterpret(Float64, upper)
end

function _tolerance_norm_is_covered(limit, values::AbstractVector{Float64})
    checked = _tolerance_nonnegative(limit, "norm limit")
    return _tolerance_square_covers(checked, _tolerance_exact_squared_norm(values))
end

function _tolerance_upper_product(left, right)
    left = _tolerance_nonnegative(left, "product")
    right = _tolerance_nonnegative(right, "product")
    (left == 0.0 || right == 0.0) && return 0.0
    left_integer, left_exponent = _tolerance_dyadic(left)
    right_integer, right_exponent = _tolerance_dyadic(right)
    exact = left_integer * right_integer
    exponent = left_exponent + right_exponent
    candidate = left * right
    isfinite(candidate) ||
        throw(DiagnosticError(:invalid_tolerance_evidence, "product must remain finite"))
    while true
        integer, candidate_exponent = _tolerance_dyadic(candidate)
        _tolerance_scaled_covers(integer, candidate_exponent, exact, exponent) &&
            return candidate
        candidate = nextfloat(candidate)
    end
end

function _tolerance_upper_sum(left, right)
    left = _tolerance_nonnegative(left, "sum")
    right = _tolerance_nonnegative(right, "sum")
    left_integer, left_exponent = _tolerance_dyadic(left)
    right_integer, right_exponent = _tolerance_dyadic(right)
    exponent = min(left_exponent, right_exponent)
    exact =
        (left_integer << (left_exponent - exponent)) +
        (right_integer << (right_exponent - exponent))
    candidate = left + right
    isfinite(candidate) ||
        throw(DiagnosticError(:invalid_tolerance_evidence, "sum must remain finite"))
    while true
        integer, candidate_exponent = _tolerance_dyadic(candidate)
        _tolerance_scaled_covers(integer, candidate_exponent, exact, exponent) &&
            return candidate
        candidate = nextfloat(candidate)
    end
end
