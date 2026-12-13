using System;
using System.Linq;
using System.Numerics;
using Kamerton.DataTypes;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Runner;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.ScalarConversions;

/// <summary>Verifies strict conversion consumes only an authenticated direct-route binding.</summary>
public sealed class WhenScalarConversionOperationExecutes
{
    /// <summary>
    /// Checks the documented public platform cast against every existing BF16 KAT row, including ties.
    /// </summary>
    [Theory]
    [InlineData("positive_zero", Label = "positive-zero")]
    [InlineData("negative_zero", Label = "negative-zero")]
    [InlineData("below_even_midpoint", Label = "below-even-midpoint")]
    [InlineData("even_midpoint", Label = "even-midpoint")]
    [InlineData("above_even_midpoint", Label = "above-even-midpoint")]
    [InlineData("odd_lower_midpoint", Label = "odd-midpoint")]
    [InlineData("negative_even_midpoint", Label = "negative-midpoint")]
    [InlineData("zero_subnormal_midpoint", Label = "zero-subnormal-midpoint")]
    [InlineData("above_zero_subnormal_midpoint", Label = "above-zero-subnormal-midpoint")]
    [InlineData("below_subnormal_normal_midpoint", Label = "below-normal-midpoint")]
    [InlineData("subnormal_normal_midpoint", Label = "normal-midpoint")]
    [InlineData("above_subnormal_normal_midpoint", Label = "above-normal-midpoint")]
    [InlineData("normal_carry", Label = "normal-carry")]
    [InlineData("finite_overflow_midpoint", Label = "finite-overflow-midpoint")]
    public void ShouldMatchEngineCodecWhenPublicBFloat16ConversionConsumesKnownAnswers(string caseId)
    {
        // Given: One authenticated existing BF16 conversion row, without a replacement fixture or golden.
        ScalarConversionBFloat16KatRow row = ScalarConversionKatFixture
            .BFloat16Rows.ToArray()
            .Single(candidate => candidate.CaseId == caseId);
        double source = BitConverter.UInt64BitsToDouble(row.SourceBits);

        // When: The ordinary public platform cast converts the original source value.
        ushort actualBits = BitConverter.BFloat16ToUInt16Bits((BFloat16)source);

        // Then: Its raw result matches both the retained KAT and engine codec, including overflow encoding.
        // Strict source/result admission remains a separate graph responsibility, not a promise of the cast.
        Assert.Equal(row.ExpectedBits, actualBits);
        Assert.Equal(ScalarConversionArithmetic.ToBFloat16Bits(source), actualBits);
    }

    /// <summary>Checks the documented float cast at an exactly binary32-representable BF16 midpoint.</summary>
    [Fact]
    public void ShouldMatchEngineCodecWhenPublicFloatBFloat16ConversionConsumesExactMidpoint()
    {
        // Given: The existing even-midpoint KAT row is exactly representable as binary32.
        ScalarConversionBFloat16KatRow row = ScalarConversionKatFixture
            .BFloat16Rows.ToArray()
            .Single(candidate => candidate.CaseId == "even_midpoint");
        float source = (float)BitConverter.UInt64BitsToDouble(row.SourceBits);

        // When: The public float-to-BFloat16 operator converts that midpoint.
        ushort actualBits = BitConverter.BFloat16ToUInt16Bits((BFloat16)source);

        // Then: Widening proves exact input preservation and both independent bit expectations agree.
        Assert.Equal(row.SourceBits, BitConverter.DoubleToUInt64Bits(source));
        Assert.Equal(row.ExpectedBits, actualBits);
        Assert.Equal(ScalarConversionArithmetic.ToBFloat16Bits(source), actualBits);
    }

    /// <summary>Verifies every finite-result binary32 KAT row through the bound operation.</summary>
    [Fact]
    public void ShouldReturnExactBinary32BitsWhenEveryFiniteResultKatRowExecutes()
    {
        // Given: an authenticated binary32 conversion binding
        ConversionBinding binding = ResolveBinding(EducationalExecutionProfile.Fp32Diagnostic);

        // When: every finite-output binary32 KAT row executes through the bound operation
        foreach (ScalarConversionBinary32KatRow row in ScalarConversionKatFixture.Binary32Rows)
        {
            if ((row.ExpectedBits & 0x7F80_0000U) == 0x7F80_0000U)
            {
                continue;
            }

            float observed = ScalarConversion.ConvertToBinary32(
                BitConverter.UInt64BitsToDouble(row.SourceBits),
                binding
            );

            // Then: each result has the exact binary32 KAT bits
            Assert.Equal(row.ExpectedBits, BitConverter.SingleToUInt32Bits(observed));
        }
    }

    /// <summary>Verifies every finite-result bfloat16 KAT row through the bound operation.</summary>
    [Fact]
    public void ShouldReturnExactBFloat16BitsWhenEveryFiniteResultKatRowExecutes()
    {
        // Given: an authenticated bfloat16 conversion binding
        ConversionBinding binding = ResolveBinding(EducationalExecutionProfile.Bfloat16Conformance);

        // When: every finite-output bfloat16 KAT row executes through the bound operation
        foreach (ScalarConversionBFloat16KatRow row in ScalarConversionKatFixture.BFloat16Rows)
        {
            if ((row.ExpectedBits & 0x7F80U) == 0x7F80U)
            {
                continue;
            }

            BFloat16 observed = ScalarConversion.ConvertToBFloat16(
                BitConverter.UInt64BitsToDouble(row.SourceBits),
                binding
            );

            // Then: each result has the exact bfloat16 KAT bits
            Assert.Equal(row.ExpectedBits, BitConverter.BFloat16ToUInt16Bits(observed));
        }
    }

    /// <summary>Verifies finite overflow is arithmetic evidence but never strict success.</summary>
    [Fact]
    public void ShouldRefuseAtomicallyWhenFiniteSourceRoundsToInfinity()
    {
        // Given: authenticated bindings and finite sources that round to infinity
        ConversionBinding binary32 = ResolveBinding(EducationalExecutionProfile.Fp32Diagnostic);
        ConversionBinding bfloat16 = ResolveBinding(EducationalExecutionProfile.Bfloat16Conformance);
        double binary32Overflow = BitConverter.UInt64BitsToDouble(0x47EF_FFFF_F000_0000UL);
        double bfloat16Overflow = BitConverter.UInt64BitsToDouble(0x47EF_F000_0000_0000UL);

        // When: each strict conversion is attempted
        void ConvertBinary32()
        {
            ScalarConversion.ConvertToBinary32(binary32Overflow, binary32);
        }

        void ConvertBFloat16()
        {
            ScalarConversion.ConvertToBFloat16(bfloat16Overflow, bfloat16);
        }

        // Then: both routes reject their non-finite results atomically
        Assert.Throws<NonFiniteException>(ConvertBinary32);
        Assert.Throws<NonFiniteException>(ConvertBFloat16);
    }

    /// <summary>Verifies strict conversion rejects every non-finite source classification.</summary>
    /// <param name="sourceBits">The binary64 source bits.</param>
    [Theory]
    [InlineData(0x7FF0_0000_0000_0000UL, Label = "positive_infinity")]
    [InlineData(0xFFF0_0000_0000_0000UL, Label = "negative_infinity")]
    [InlineData(0x7FF8_0000_0000_0001UL, Label = "nan")]
    public void ShouldRefuseAtomicallyWhenSourceIsNonFinite(ulong sourceBits)
    {
        // Given: an authenticated binding and a non-finite binary64 source
        ConversionBinding binding = ResolveBinding(EducationalExecutionProfile.Fp32Diagnostic);
        double source = BitConverter.UInt64BitsToDouble(sourceBits);

        // When: strict binary32 conversion is attempted
        void Convert()
        {
            ScalarConversion.ConvertToBinary32(source, binding);
        }

        // Then: strict finite validation rejects the source
        Assert.Throws<NonFiniteException>(Convert);
    }

    /// <summary>Verifies an authenticated route cannot be substituted across destinations.</summary>
    [Fact]
    public void ShouldRejectBindingWhenDestinationRouteDoesNotMatchOperation()
    {
        // Given: an authenticated bfloat16 route binding
        ConversionBinding binding = ResolveBinding(EducationalExecutionProfile.Bfloat16Conformance);

        // When: the binding is used for a binary32 operation
        void Convert()
        {
            ScalarConversion.ConvertToBinary32(1.0, binding);
        }

        // Then: destination-route authentication rejects the binding
        Assert.Throws<DataTypeBindingAuthenticationException>(Convert);
    }

    /// <summary>Verifies missing binding material fails authentication before arithmetic.</summary>
    [Fact]
    public void ShouldRejectBindingWhenAuthenticatedCapabilityIsMissing()
    {
        // Given: a finite source without an authenticated binding
        const double Source = 1.0;

        // When: binary32 conversion is attempted
        static void Convert()
        {
            ScalarConversion.ConvertToBinary32(Source, null!);
        }

        // Then: binding authentication rejects the call before arithmetic
        Assert.Throws<DataTypeBindingAuthenticationException>(Convert);
    }

    private static ConversionBinding ResolveBinding(EducationalExecutionProfile profile)
    {
        DataTypeBindingResolution<ConversionBindingResult> resolution = DataTypeBindingCompositionRoot
            .CreateProduction(new ValidatedExecutionConfiguration(profile))
            .ResolveConfiguredConversion();
        Assert.Null(resolution.Refusal);
        return Assert.IsType<ConversionBindingResult>(resolution.Value).Binding;
    }
}
