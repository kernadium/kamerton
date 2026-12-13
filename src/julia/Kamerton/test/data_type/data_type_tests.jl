@testset "Should match direct fp32 RNE bits when every finite asset row executes [$case_id]" for (
        case_id,
        source_bits,
        expected_bits,
    ) in FP32_SCALAR_CONVERSION_KATS
    # Given: one frozen scalar-conversion row and internally authenticated direct route
    source = reinterpret(Float64, UInt64(source_bits))
    binding = authenticated_conversion_binding(Kamerton.FP32)

    # When: direct round-to-nearest-ties-to-even conversion executes
    observed_bits = destination_bits(convert_scalar(source, binding))

    # Then: no intermediate conversion changes the exact destination bits
    @test observed_bits == expected_bits
end

@testset "Should match direct bf16 RNE bits when every finite asset row executes [$case_id]" for (
        case_id,
        source_bits,
        expected_bits,
    ) in BF16_SCALAR_CONVERSION_KATS
    # Given: one frozen scalar-conversion or double-rounding witness row
    source = reinterpret(Float64, UInt64(source_bits))
    binding = authenticated_conversion_binding(Kamerton.BF16)

    # When: direct conversion executes without an fp32 intermediary
    observed_bits = destination_bits(convert_scalar(source, binding))

    # Then: every direct result, including negative witnesses, is exact
    @test observed_bits == expected_bits
end

@testset "Should refuse non-finite values when strict scalar conversion executes [$case_id]" for (
    case_id,
    destination_dtype,
    source_bits,
) in (
    ("positive-infinity-source", Kamerton.FP32, 0x7ff0000000000000),
    ("negative-infinity-source", Kamerton.FP32, 0xfff0000000000000),
    ("nan-source", Kamerton.FP32, 0x7ff8000000000001),
    ("fp32-finite-overflow", Kamerton.FP32, 0x47effffff0000000),
    ("bf16-finite-overflow", Kamerton.BF16, 0x47eff00000000000),
)
    # Given: authenticated authority and a source or rounded result that is non-finite
    source = reinterpret(Float64, UInt64(source_bits))
    binding = authenticated_conversion_binding(destination_dtype)

    # When: strict direct round-to-nearest-ties-to-even conversion executes
    conversion = () -> convert_scalar(source, binding)

    # Then: no non-finite destination becomes a successful operation result
    @test_throws DataTypeError conversion()
end

@testset "Should retain overflow bits when strict scalar conversion refuses the result" begin
    # Given: both finite source rows at the asset's destination-infinity midpoint
    fp32_source_bits = UInt64(0x47effffff0000000)
    bf16_source_bits = UInt64(0x47eff00000000000)
    fp32_binding = authenticated_conversion_binding(Kamerton.FP32)
    bf16_binding = authenticated_conversion_binding(Kamerton.BF16)

    # When: direct arithmetic is inspected and finite-checked operations are attempted
    fp32_arithmetic_bits = Kamerton._binary64_to_binary32_bits(fp32_source_bits)
    bf16_arithmetic_bits = Kamerton._binary64_to_bfloat16_bits(bf16_source_bits)
    fp32_conversion =
        () -> convert_scalar(reinterpret(Float64, fp32_source_bits), fp32_binding)
    bf16_conversion =
        () -> convert_scalar(reinterpret(Float64, bf16_source_bits), bf16_binding)

    # Then: arithmetic matches both remaining KAT rows but nonfinite success stays forbidden
    @test fp32_arithmetic_bits == 0x7f800000
    @test bf16_arithmetic_bits == 0x7f80
    @test_throws DataTypeError fp32_conversion()
    @test_throws DataTypeError bf16_conversion()
end

@testset "Should reject an inexact source when authenticated scalar conversion is requested [$case_id]" for (
    case_id,
    source,
) in (
    ("fp32-source", 1.0f0),
    ("integer-source", 1),
    ("missing-source", nothing),
)
    # Given: valid conversion authority paired with a non-Float64 source
    binding = authenticated_conversion_binding(Kamerton.FP32)

    # When: scalar conversion validates its borrowed input type
    conversion = () -> convert_scalar(source, binding)

    # Then: source substitution fails before conversion arithmetic
    @test_throws DataTypeError conversion()
end
