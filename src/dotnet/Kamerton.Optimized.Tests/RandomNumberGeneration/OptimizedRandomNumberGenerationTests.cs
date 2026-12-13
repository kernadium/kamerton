using System;
using Kamerton.RandomNumberGeneration;
using Xunit;
using FamilyPrng = Kamerton.RandomNumberGeneration.RandomNumberGeneration;

namespace Kamerton.Optimized.Tests.RandomNumberGeneration;

/// <summary>Verifies dotnet_optimized's three PRNG façade operations consume the shared leaf.</summary>
public sealed class OptimizedRandomNumberGenerationTests
{
    /// <summary>Verifies exact numeric stream identity and seed retention.</summary>
    [Fact]
    public void ShouldRetainIdentityWhenRegisteredStreamIsConstructed()
    {
        // Given: a registered parameter stream and one nonzero seed.
        const ulong StreamId = 0x1000_0000_0000_0000UL;
        const ulong Seed = 0x0123_4567_89AB_CDEFUL;

        // When: dotnet_optimized constructs the immutable stream.
        RandomStream observed = FamilyPrng.ConstructStream(StreamId, Seed);

        // Then: the shared value preserves both exact identities.
        Assert.Equal(StreamId, observed.StreamId);
        Assert.Equal(Seed, observed.Seed);
    }

    /// <summary>Verifies dotnet_optimized reaches the frozen Philox random-access prefix.</summary>
    [Fact]
    public void ShouldMatchFrozenPrefixWhenRegisteredStreamIsRead()
    {
        // Given: the first registered parameter stream at seed zero.
        RandomStream stream = FamilyPrng.ConstructStream(0x1000_0000_0000_0000UL, 0UL);

        // When: dotnet_optimized generates its first four random-access words.
        uint[] observed = FamilyPrng.GenerateWords(stream, UInt128.Zero, (UInt128)4);

        // Then: the result matches the frozen PRNG-001 prefix.
        Assert.Equal([0x587B_E05DU, 0xCCEB_B3D7U, 0x5DD6_29EFU, 0xBECE_FE79U], observed);
    }

    /// <summary>Verifies the exact terminal range and fresh-result ownership.</summary>
    [Fact]
    public void ShouldReturnFreshBoundaryWordsWhenRangeEndsAtDomainLimit()
    {
        // Given: the final two word offsets in the frozen unsigned-66-bit domain.
        RandomStream stream = FamilyPrng.ConstructStream(0x1000_0000_0000_0000UL, 0UL);
        UInt128 wordOffset = (UInt128.One << 66) - (UInt128)2;

        // When: dotnet_optimized generates the terminal range twice and the first result is mutated.
        uint[] first = FamilyPrng.GenerateWords(stream, wordOffset, (UInt128)2);
        uint[] second = FamilyPrng.GenerateWords(stream, wordOffset, (UInt128)2);
        first[0] = 0U;

        // Then: the second result is independent and retains the exact boundary vector.
        Assert.NotSame(first, second);
        Assert.Equal([0x41A3_3495U, 0x3CA5_C064U], second);
    }

    /// <summary>Verifies the dotnet_optimized façade preserves shared stream and range refusals.</summary>
    [Theory]
    [InlineData("stream", "streamId", Label = "unassigned-stream")]
    [InlineData("range", "wordCount", Label = "range-after-domain")]
    public void ShouldRejectInvalidInputWhenPrngBoundaryIsCrossed(string failureCase, string expectedParameter)
    {
        // Given: either an unassigned stream or a range ending past the u66 domain.
        RandomStream? stream = failureCase == "range" ? FamilyPrng.ConstructStream(0x1000_0000_0000_0000UL, 0UL) : null;

        // When: the matching dotnet_optimized PRNG operation validates its complete input.
        RandomInputException error = Assert.Throws<RandomInputException>(() =>
            failureCase == "stream"
                ? FamilyPrng.ConstructStream(0UL, 0UL)
                : FamilyPrng.GenerateWords(stream!, (UInt128.One << 66) - UInt128.One, (UInt128)2)
        );

        // Then: the refusal retains the exact offending parameter identity.
        Assert.Equal(expectedParameter, error.ParamName);
    }
}
