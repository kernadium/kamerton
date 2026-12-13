function _strict_fixture_row_refused(prefix::String, row)
    if prefix == "div32"
        return (row.numerator_bits & 0x7f800000) == 0x7f800000 ||
               (row.denominator_bits & 0x7f800000) == 0x7f800000 ||
               (row.denominator_bits & 0x7fffffff) == 0
    end
    bits = row.input_bits
    (bits & 0x7f800000) == 0x7f800000 && return true
    return prefix == "log32" ? ((bits & 0x80000000) != 0 || (bits & 0x7fffffff) == 0) :
           ((bits & 0x80000000) != 0 && (bits & 0x7fffffff) != 0)
end

function _append_strict_logarithm_witnesses!(witnesses, fixture)
    for (index, row) in enumerate(fixture.logarithm_rows)
        witness_id = "log32.$(index - 1)"
        input = reinterpret(Float32, row.input_bits)
        push!(
            witnesses,
            _strict_fixture_row_refused("log32", row) ?
            _strict_refusal_witness(witness_id, () -> _core_math_log32(input)) :
            _strict_value_witness(
                witness_id,
                row.expected_bits,
                row.expected_class,
                _core_math_log32(input),
            ),
        )
    end
    return nothing
end

function _strict_environment_supported()
    large_binary64 = _binary64(0x4340000000000000)
    rounded_binary64 = large_binary64 + 1.0
    rounded_binary64 - large_binary64 == 0.0 || return false

    half_binary32_ulp = reinterpret(Float32, UInt32(0x33800000))
    rounded_binary32 = Float32(1.0f0 + half_binary32_ulp)
    reinterpret(UInt32, Float32(rounded_binary32 - 1.0f0)) == 0 || return false

    multiply_left = _binary64(0x3ff0000002000000)
    multiply_right = _binary64(0x3feffffffc000000)
    rounded_product = multiply_left * multiply_right
    reinterpret(UInt64, rounded_product + -1.0) == 0 || return false
    reinterpret(UInt64, fma(multiply_left, multiply_right, -1.0)) == 0xbc90000000000000 ||
        return false

    square_first = reinterpret(Float32, UInt32(0x3e727f24))
    square_second = reinterpret(Float32, UInt32(0x3ccbb16d))
    first_squared = Float32(square_first * square_first)
    second_squared = Float32(square_second * square_second)
    reinterpret(UInt32, Float32(first_squared + second_squared)) == 0x3d683cea ||
        return false
    reinterpret(UInt32, fma(square_first, square_first, second_squared)) == 0x3d683ceb ||
        return false
    reinterpret(UInt32, Float32(1.0f0 + half_binary32_ulp)) == 0x3f800000 || return false
    odd_lower = reinterpret(Float32, UInt32(0x3f800001))
    return reinterpret(UInt32, Float32(odd_lower + half_binary32_ulp)) == 0x3f800002
end

function _throws_random_input(operation)
    try
        operation()
        return false
    catch error
        return error isa RandomInputError
    end
end

function _matches_fixture_result(
    observed::Float32,
    expected_bits::Union{Nothing,UInt32},
    expected_class::Symbol,
)
    expected_bits !== nothing && return reinterpret(UInt32, observed) == expected_bits
    expected_class === :positive_infinity && return observed == Inf32
    expected_class === :negative_infinity && return observed == -Inf32
    return expected_class === :nan && isnan(observed)
end

"""
One executed strict binary32 witness. Words are 64-bit: the low 32 bits carry a binary32 result;
`_STRICT_WITNESS_REFUSAL` marks the `RandomInputError` refusal the fixture expects for a non-finite
or out-of-domain operand (observed 0 when that refusal did not happen); an expected non-finite
class compares by class, its expected word being that class's canonical binary32 bits.
"""
struct _StrictMathWitness
    witness_id::String
    expected_word::UInt64
    observed_word::UInt64
    passed::Bool
end

const _STRICT_WITNESS_REFUSAL = UInt64(1) << 32
const _STRICT_WITNESS_HOLDS = UInt64(1)

function _strict_expected_word(expected_bits::Union{Nothing,UInt32}, expected_class::Symbol)
    expected_bits !== nothing && return UInt64(expected_bits)
    expected_class === :positive_infinity && return UInt64(0x7f800000)
    expected_class === :negative_infinity && return UInt64(0xff800000)
    return UInt64(0x7fc00000)
end

function _strict_value_witness(
    witness_id::String,
    row_bits::Union{Nothing,UInt32},
    row_class::Symbol,
    observed::Float32,
)
    return _StrictMathWitness(
        witness_id,
        _strict_expected_word(row_bits, row_class),
        UInt64(reinterpret(UInt32, observed)),
        _matches_fixture_result(observed, row_bits, row_class),
    )
end

function _strict_refusal_witness(witness_id::String, operation)
    refused = _throws_random_input(operation)
    return _StrictMathWitness(
        witness_id,
        _STRICT_WITNESS_REFUSAL,
        refused ? _STRICT_WITNESS_REFUSAL : UInt64(0),
        refused,
    )
end

"""Execute the environment check and every retained fixture row, in fixture order."""
function _strict_fixture_witnesses(fixture::_StrictMathFixture)
    environment = _strict_environment_supported()
    witnesses = _StrictMathWitness[_StrictMathWitness(
        "environment",
        _STRICT_WITNESS_HOLDS,
        environment ? _STRICT_WITNESS_HOLDS : UInt64(0),
        environment,
    )]
    _append_strict_logarithm_witnesses!(witnesses, fixture)
    for (index, row) in enumerate(fixture.division_rows)
        witness_id = "div32.$(index - 1)"
        numerator = reinterpret(Float32, row.numerator_bits)
        denominator = reinterpret(Float32, row.denominator_bits)
        push!(
            witnesses,
            _strict_fixture_row_refused("div32", row) ?
            _strict_refusal_witness(
                witness_id,
                () -> _strict_divide32(numerator, denominator),
            ) :
            _strict_value_witness(
                witness_id,
                row.expected_bits,
                row.expected_class,
                _strict_divide32(numerator, denominator),
            ),
        )
    end
    for (index, row) in enumerate(fixture.square_root_rows)
        witness_id = "sqrt32.$(index - 1)"
        input = reinterpret(Float32, row.input_bits)
        push!(
            witnesses,
            _strict_fixture_row_refused("sqrt32", row) ?
            _strict_refusal_witness(witness_id, () -> _strict_square_root32(input)) :
            _strict_value_witness(
                witness_id,
                row.expected_bits,
                row.expected_class,
                _strict_square_root32(input),
            ),
        )
    end
    return Tuple(witnesses)
end

_strict_fixture_supported(fixture::_StrictMathFixture) =
    all(witness -> witness.passed, _strict_fixture_witnesses(fixture)[2:end])

_strict_normal_math_supported(fixture::_StrictMathFixture) =
    all(witness -> witness.passed, _strict_fixture_witnesses(fixture))

"""Execute the retained strict binary32 battery again in this process and return its witnesses."""
function _strict_math_witnesses()
    fixture = _AUTHENTICATED_STRICT_MATH_FIXTURE[]
    fixture === nothing && throw(
        StrictMathFixtureError(
            "strict-math fixture has not been authenticated for this process",
        ),
    )
    return _strict_fixture_witnesses(fixture)
end

const _STRICT_NORMAL_MATH_IS_SUPPORTED = Ref(false)

function _initialize_strict_normal_math!()
    fixture = _load_strict_math_fixture()
    _AUTHENTICATED_STRICT_MATH_FIXTURE[] = fixture
    _STRICT_NORMAL_MATH_IS_SUPPORTED[] = _strict_normal_math_supported(fixture)
    return nothing
end

"""Return whether this pinned Julia runtime passed the retained strict binary32 battery."""
strict_normal_math_supported() = _STRICT_NORMAL_MATH_IS_SUPPORTED[]
