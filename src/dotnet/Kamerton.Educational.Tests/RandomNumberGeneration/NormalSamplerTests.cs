using System;
using Kamerton.Educational.RandomNumberGeneration;
using Kamerton.RandomNumberGeneration;
using Kamerton.TestSupport.Parameter;
using Xunit;

namespace Kamerton.Educational.Tests.RandomNumberGeneration;

/// <summary>Verifies the finite PRNG-001 normal address map.</summary>
public sealed class WhenANormalAddressIsDerived : NormalSamplerAddressSuite
{
    internal override (ulong StreamId, ulong BlockCounter, int FirstLane, int SecondLane) DeriveAddress(
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        uint samplerAttempt
    )
    {
        return NormalSampler.Address(randomMatrixOrdinal, elementIndex, samplerAttempt);
    }
}

/// <summary>Verifies exact indexed Marsaglia conversion through an identified math seam.</summary>
public sealed class WhenAnIndexedNormalIsConverted
{
    /// <summary>Verifies retained independent sampler rows and every strict-math input bit pattern.</summary>
    [Theory]
    [InlineData(
        0UL,
        0UL,
        0UL,
        0x3F47_EEB0U,
        0xBE7D_218BU,
        0x3EFD_218BU,
        0x3F22_0F04U,
        0x3F4B_AF01U,
        0xBE9E_2D6BU,
        Label = "seed-zero-attempt-one"
    )]
    [InlineData(
        1UL,
        1UL,
        1UL,
        0x3F0E_10ABU,
        0xBF16_C1A0U,
        0x3F96_C1A0U,
        0x4007_D4ADU,
        0x3FBA_796EU,
        0x3F87_9096U,
        Label = "seed-one-attempt-one"
    )]
    [InlineData(
        5UL,
        0UL,
        0UL,
        0x3C2F_2018U,
        0xC091_3BDFU,
        0x4111_3BDFU,
        0x4454_4DE8U,
        0x41E9_2173U,
        0x400C_54F2U,
        Label = "seed-five-attempt-zero"
    )]
    [InlineData(
        ulong.MaxValue,
        300_000_001UL,
        ulong.MaxValue,
        0x3ECF_3AF1U,
        0xBF67_8CEEU,
        0x3FE7_8CEEU,
        0x408F_059CU,
        0x4007_4D7AU,
        0xBF03_8FE7U,
        Label = "maximum-address"
    )]
    public void ShouldMatchRetainedBitsWhenIndexedNormalIsConverted(
        ulong key,
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        uint expectedRadiusBits,
        uint logarithmBits,
        uint expectedNumeratorBits,
        uint quotientBits,
        uint multiplierBits,
        uint expectedResultBits
    )
    {
        // Given: A retained math seam that authenticates every conversion intermediate.
        RetainedKnownAnswerNormalMath normalMath = new(
            expectedRadiusBits,
            logarithmBits,
            expectedNumeratorBits,
            quotientBits,
            multiplierBits
        );

        // When: The indexed normal coordinate is converted.
        float observed = NormalSampler.Convert(key, randomMatrixOrdinal, elementIndex, normalMath);

        // Then: The result bits and three-operation path match the retained answer.
        Assert.Equal(expectedResultBits, BitConverter.SingleToUInt32Bits(observed));
        Assert.Equal(3, normalMath.OperationCount);
    }

    /// <summary>Verifies address refusal occurs before any strict-math operation.</summary>
    [Fact]
    public void ShouldRejectBeforeMathWhenMatrixOrdinalIsOutsideDomain()
    {
        // Given: A recording math provider and an out-of-domain matrix ordinal.
        RecordingNormalMath normalMath = new();

        // When: Indexed normal conversion is attempted.
        RandomInputException error = Assert.Throws<RandomInputException>(() =>
            NormalSampler.Convert(0UL, 300_000_002UL, 0UL, normalMath)
        );

        // Then: Address validation refuses before any math operation executes.
        Assert.Equal("randomMatrixOrdinal", error.ParamName);
        Assert.Equal(0, normalMath.OperationCount);
    }

    /// <summary>Verifies a proof provider's refusal is neither relabeled nor swallowed.</summary>
    [Fact]
    public void ShouldPropagateProviderFailureWhenStrictMathRefuses()
    {
        // Given: A strict-math provider configured to throw its own failure.
        InvalidOperationException providerFailure = new("strict provider refused");
        ThrowingNormalMath normalMath = new(providerFailure);

        // When: Indexed normal conversion reaches the provider.
        InvalidOperationException observed = Assert.Throws<InvalidOperationException>(() =>
            NormalSampler.Convert(5UL, 0UL, 0UL, normalMath)
        );

        // Then: Conversion propagates the exact provider failure unchanged.
        Assert.Same(providerFailure, observed);
    }
}

/// <summary>Verifies dotnet_educational owns bounded normal-window exhaustion.</summary>
public sealed class WhenANormalWindowIsExhausted
{
    /// <summary>Verifies the real bounded path reads every forced pair before exact refusal.</summary>
    [Fact]
    public void ShouldReadCompleteWindowWhenEveryForcedPairIsRejected()
    {
        // Given: A forced source whose complete bounded window contains only rejected pairs.
        RecordingNormalMath normalMath = new();
        ForcedNormalWordSource wordSource = new(
            expectedKey: 0x0123UL,
            expectedRandomMatrixOrdinal: 3UL,
            expectedElementIndex: 5UL
        );

        // When: Indexed normal conversion consumes the bounded attempt window.
        NormalSamplerWindowExhaustedException error = Assert.Throws<NormalSamplerWindowExhaustedException>(() =>
            NormalSampler.Convert(0x0123UL, 3UL, 5UL, normalMath, wordSource)
        );

        // Then: Exhaustion is reported after every word is read and no math executes.
        Assert.Equal("normal_sampler_window_exhausted", error.Message);
        Assert.Equal(512, wordSource.ReadCount);
        Assert.Equal(0, normalMath.OperationCount);
    }
}

internal sealed class RetainedKnownAnswerNormalMath(
    uint expectedRadiusBits,
    uint logarithmBits,
    uint expectedNumeratorBits,
    uint quotientBits,
    uint multiplierBits
) : INormalMath
{
    internal int OperationCount { get; private set; }

    string INormalMath.Identity => "retained_strict_math_kat_v1";

    float INormalMath.Log32(float value)
    {
        Assert.Equal(expectedRadiusBits, BitConverter.SingleToUInt32Bits(value));
        OperationCount++;
        return BitConverter.UInt32BitsToSingle(logarithmBits);
    }

    float INormalMath.Divide32(float numerator, float denominator)
    {
        Assert.Equal(expectedNumeratorBits, BitConverter.SingleToUInt32Bits(numerator));
        Assert.Equal(expectedRadiusBits, BitConverter.SingleToUInt32Bits(denominator));
        OperationCount++;
        return BitConverter.UInt32BitsToSingle(quotientBits);
    }

    float INormalMath.SquareRoot32(float value)
    {
        Assert.Equal(quotientBits, BitConverter.SingleToUInt32Bits(value));
        OperationCount++;
        return BitConverter.UInt32BitsToSingle(multiplierBits);
    }
}

internal sealed class RecordingNormalMath : INormalMath
{
    internal int OperationCount { get; private set; }

    string INormalMath.Identity => "recording_test_double";

    float INormalMath.Log32(float value)
    {
        OperationCount++;
        return value;
    }

    float INormalMath.Divide32(float numerator, float denominator)
    {
        OperationCount++;
        return numerator / denominator;
    }

    float INormalMath.SquareRoot32(float value)
    {
        OperationCount++;
        return value;
    }
}

internal sealed class ThrowingNormalMath(InvalidOperationException failure) : INormalMath
{
    string INormalMath.Identity => "throwing_test_double";

    float INormalMath.Log32(float value)
    {
        _ = value;
        throw failure;
    }

    float INormalMath.Divide32(float numerator, float denominator)
    {
        throw new InvalidOperationException("Division must remain unreachable after logarithm refusal.");
    }

    float INormalMath.SquareRoot32(float value)
    {
        throw new InvalidOperationException("Square root must remain unreachable after logarithm refusal.");
    }
}

internal sealed class ForcedNormalWordSource(
    ulong expectedKey,
    ulong expectedRandomMatrixOrdinal,
    ulong expectedElementIndex
) : NormalSampler.INormalWordSource
{
    internal int ReadCount { get; private set; }

    uint NormalSampler.INormalWordSource.Read(RandomStream stream, ulong blockCounter, int lane)
    {
        uint samplerAttempt = checked((uint)(ReadCount / 2));
        (ulong expectedStreamId, ulong expectedBlockCounter, int expectedFirstLane, int expectedSecondLane) =
            NormalSampler.Address(expectedRandomMatrixOrdinal, expectedElementIndex, samplerAttempt);
        int expectedLane = ReadCount % 2 == 0 ? expectedFirstLane : expectedSecondLane;
        Assert.Equal(expectedKey, stream.Seed);
        Assert.Equal(expectedStreamId, stream.StreamId);
        Assert.Equal(expectedBlockCounter, blockCounter);
        Assert.Equal(expectedLane, lane);
        ReadCount++;
        return 0U;
    }
}
