@testset "Should map lane pairs when a parameter normal address is derived [$case_id]" for (
    case_id,
    sampler_attempt,
    expected_stream_id,
    expected_first_lane,
    expected_second_lane,
) in (
    ("first-lane-pair", 0, 0x1800000000000380, 0, 1),
    ("second-lane-pair", 1, 0x1800000000000380, 2, 3),
    ("next-stream", 2, 0x1800000000000381, 0, 1),
)
    # Given: one registered matrix, element, and bounded sampler attempt

    # When: the PRNG-001 normal address is derived
    address = parameter_normal_address(
        random_matrix_ordinal = 7,
        element_index = 11,
        sampler_attempt = sampler_attempt,
    )

    # Then: attempt halves select streams while parity selects adjacent lanes
    @test address.stream_id == expected_stream_id
    @test address.block_counter == 11
    @test address.first_lane == expected_first_lane
    @test address.second_lane == expected_second_lane
end

@testset "Should preserve the terminal coordinate when a parameter normal address is derived" begin
    # Given: the final matrix, counter, and sampler attempt in the normal domain

    # When: checked address arithmetic reaches every maximum
    address = parameter_normal_address(
        random_matrix_ordinal = 300_000_001,
        element_index = typemax(UInt64),
        sampler_attempt = 255,
    )

    # Then: the exact terminal stream and lane pair remain representable
    @test address == NormalAddress(0x18000008f0d180ff, typemax(UInt64), 2, 3)
end

@testset "Should refuse an invalid coordinate when a parameter normal address is derived [$case_id]" for (
    case_id,
    random_matrix_ordinal,
    element_index,
    sampler_attempt,
) in (
    ("matrix-tail", 300_000_002, 0, 0),
    ("attempt-tail", 0, 0, 256),
    ("negative-element", 0, -1, 0),
    ("boolean-attempt", 0, 0, true),
)
    # Given: one coordinate outside the frozen normal address domain

    # When: address derivation validates before producing an immutable result
    derivation =
        () -> parameter_normal_address(
            random_matrix_ordinal = random_matrix_ordinal,
            element_index = element_index,
            sampler_attempt = sampler_attempt,
        )

    # Then: no widened or type-coerced coordinate is accepted
    @test_throws RandomInputError derivation()
end

@testset "Should pass retained strict math rows when the Julia runtime is assessed" begin
    # Given: the pinned Julia runtime and the retained log, divide, and square-root battery

    # When: module admission evaluates its exact binary32 operations once
    observed = strict_normal_math_supported()

    # Then: this runtime can execute the strict normal-conversion route
    @test observed
end

# Retained PRNG-001 normal_conversion bits: (case, key, random-matrix ordinal, element, bits).
const RETAINED_NORMAL_CONVERSION_ROWS = (
    ("seed-zero", 0, 0, 0, 0xbe9e2d6b),
    ("seed-one", 1, 1, 1, 0x3f879096),
    ("rejected-first-pair", 5, 0, 0, 0x400c54f2),
    ("maximum-address", typemax(UInt64), 300_000_001, typemax(UInt64), 0xbf038fe7),
)

@testset "Should match retained bits when an indexed normal is converted [$case_id]" for (
        case_id,
        key,
        random_matrix_ordinal,
        element_index,
        expected_bits,
    ) in RETAINED_NORMAL_CONVERSION_ROWS
    # Given: one independent normal-conversion coordinate and retained binary32 result

    # When: Philox words traverse bounded Marsaglia polar and strict scalar math
    observed = normal_conversion(
        key = key,
        random_matrix_ordinal = random_matrix_ordinal,
        element_index = element_index,
    )

    # Then: the first accepted component is bit-exact
    @test reinterpret(UInt32, observed) == expected_bits
end

@testset "Should match retained bits when a matrix sampler converts an element [$case_id]" for (
        case_id,
        key,
        random_matrix_ordinal,
        element_index,
        expected_bits,
    ) in RETAINED_NORMAL_CONVERSION_ROWS
    # Given: one matrix admitted once for the whole-tensor initialization route
    sampler = Kamerton._MatrixNormalSampler(; key, random_matrix_ordinal)

    # When: the element reads each stream's Philox block once for both lane pairs
    observed = sampler(UInt64(element_index))

    # Then: the first accepted component equals the per-element conversion's retained bits
    @test reinterpret(UInt32, observed) == expected_bits
end

@testset "Should refuse the matrix when a matrix sampler is admitted outside the normal domain [$case_id]" for (
    case_id,
    key,
    random_matrix_ordinal,
) in (
    ("matrix-tail", 0, 300_000_002),
    ("negative-key", -1, 0),
    ("boolean-ordinal", 0, true),
)
    # Given: one key or ordinal outside the frozen normal address domain

    # When: the whole-matrix sampler is admitted before any element is converted
    admission = () -> Kamerton._MatrixNormalSampler(; key, random_matrix_ordinal)

    # Then: no widened or type-coerced matrix coordinate is accepted
    @test_throws RandomInputError admission()
end

@testset "Should refuse an invalid operand when strict normal math is evaluated [$case_id]" for (
    case_id,
    operation,
) in (
    ("zero-logarithm", () -> Kamerton._core_math_log32(0.0f0)),
    ("negative-logarithm", () -> Kamerton._core_math_log32(-1.0f0)),
    ("infinite-logarithm", () -> Kamerton._core_math_log32(Inf32)),
    ("zero-denominator", () -> Kamerton._strict_divide32(1.0f0, -0.0f0)),
    ("nonfinite-numerator", () -> Kamerton._strict_divide32(Inf32, 1.0f0)),
    ("negative-square-root", () -> Kamerton._strict_square_root32(-1.0f0)),
    ("nan-square-root", () -> Kamerton._strict_square_root32(Float32(NaN))),
)
    # Given: one operand outside a strict scalar operation's closed domain

    # When: the sampler-local math boundary validates the operand

    # Then: invalid math cannot become an accepted normal sample
    @test_throws RandomInputError operation()
end
