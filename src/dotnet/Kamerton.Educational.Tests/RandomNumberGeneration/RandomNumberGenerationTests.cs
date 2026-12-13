using System;
using Kamerton.RandomNumberGeneration;
using Xunit;
using FamilyPrng = Kamerton.RandomNumberGeneration.RandomNumberGeneration;

namespace Kamerton.Educational.Tests.RandomNumberGeneration;

/// <summary>Verifies immutable numeric stream admission.</summary>
public sealed class WhenARandomStreamIsConstructed
{
    /// <summary>Verifies representative assignments from every active stream class.</summary>
    [Theory]
    [InlineData(0x1000_0000_0000_0000UL, Label = "parameter-uniform-first")]
    [InlineData(0x1000_0000_11E1_A301UL, Label = "parameter-uniform-last")]
    [InlineData(0x1800_0000_0000_0000UL, Label = "parameter-normal-first")]
    [InlineData(0x1800_0008_F0D1_80FFUL, Label = "parameter-normal-last")]
    [InlineData(0x2000_0000_0000_0000UL, Label = "input-zero")]
    [InlineData(0x2000_0000_0000_0003UL, Label = "input-three")]
    [InlineData(0x2000_0000_0000_0004UL, Label = "input-four")]
    [InlineData(0x2000_0000_0000_0006UL, Label = "input-six")]
    [InlineData(0x3000_0000_0000_0000UL, Label = "target-zero")]
    [InlineData(0x3000_0000_0000_0001UL, Label = "target-one")]
    [InlineData(0x3000_0000_0000_0003UL, Label = "target-three")]
    [InlineData(0x3000_0000_0000_0004UL, Label = "target-four")]
    [InlineData(0x3000_0000_0000_0006UL, Label = "target-six")]
    [InlineData(0x4000_0000_0000_0000UL, Label = "neuron-reset-first")]
    [InlineData(0x4FFF_FFFD_2D8C_BCFFUL, Label = "neuron-reset-last")]
    [InlineData(0x5000_0000_0000_0000UL, Label = "case-generation-first")]
    [InlineData(0x5000_0000_0000_0006UL, Label = "case-generation-last")]
    public void ShouldRetainSeedAndIdentityWhenStreamIdIsAssigned(ulong streamId)
    {
        // Given: an assigned PRNG-001 stream identity and a nonzero seed.
        const ulong Seed = 0x0123_4567_89AB_CDEFUL;

        // When: the immutable random stream is constructed.
        RandomStream stream = FamilyPrng.ConstructStream(streamId, Seed);

        // Then: the stream retains the exact numeric identity and seed.
        Assert.Equal(streamId, stream.StreamId);
        Assert.Equal(Seed, stream.Seed);
    }

    /// <summary>Verifies that numeric domains do not make unassigned values consumable.</summary>
    [Theory]
    [InlineData(0UL, Label = "outside-domains")]
    [InlineData(0x1000_0000_11E1_A302UL, Label = "after-parameter-uniform")]
    [InlineData(0x17FF_FFFF_FFFF_FFFFUL, Label = "before-parameter-normal")]
    [InlineData(0x1800_0008_F0D1_8100UL, Label = "after-parameter-normal")]
    [InlineData(0x2000_0000_0000_0001UL, Label = "unassigned-input-one")]
    [InlineData(0x2000_0000_0000_0002UL, Label = "unassigned-input-ordinal")]
    [InlineData(0x2000_0000_0000_0005UL, Label = "unassigned-input-five")]
    [InlineData(0x2000_0000_0000_0007UL, Label = "unassigned-input-seven")]
    [InlineData(0x3000_0000_0000_0002UL, Label = "unassigned-target-two")]
    [InlineData(0x3000_0000_0000_0005UL, Label = "unassigned-target-five")]
    [InlineData(0x3000_0000_0000_0007UL, Label = "unassigned-target-seven")]
    [InlineData(0x4FFF_FFFD_2D8C_BD00UL, Label = "unassigned-neuron-reset-tail")]
    [InlineData(0x5000_0000_0000_0007UL, Label = "after-case-generation")]
    public void ShouldRejectUnassignedIdentityWhenStreamIsConstructed(ulong streamId)
    {
        // Given: an unassigned numeric stream identity and a valid seed.
        const ulong Seed = 0UL;

        // When: stream construction attempts to admit the identity.
        RandomInputException error = Assert.Throws<RandomInputException>(() =>
            FamilyPrng.ConstructStream(streamId, Seed)
        );

        // Then: validation identifies the unassigned stream ID.
        Assert.Equal("streamId", error.ParamName);
        Assert.Contains("not assigned", error.Message, StringComparison.Ordinal);
    }
}

/// <summary>Verifies checked random access and fresh word materialization.</summary>
public sealed class WhenAWordRangeIsGenerated
{
    /// <summary>Verifies the frozen first block for the first parameter stream.</summary>
    [Fact]
    public void ShouldMatchFrozenPrefixWhenRegisteredStreamIsRead()
    {
        // Given: the first registered parameter stream at seed zero.
        RandomStream stream = ParameterStream();

        // When: its first four random-access words are generated.
        uint[] observed = FamilyPrng.GenerateWords(stream, UInt128.Zero, (UInt128)4);

        // Then: the words match the frozen PRNG-001 prefix.
        Assert.Equal([0x587B_E05DU, 0xCCEB_B3D7U, 0x5DD6_29EFU, 0xBECE_FE79U], observed);
    }

    /// <summary>Verifies both key halves and both high-counter words through random access.</summary>
    [Fact]
    public void ShouldMapNonzeroSeedAndHighCounterWhenRegisteredStreamIsRead()
    {
        // Given: a registered stream with nonzero seed and high counter address.
        RandomStream stream = FamilyPrng.ConstructStream(0x1000_0000_0000_0000UL, 0x0123_4567_89AB_CDEFUL);
        UInt128 wordOffset = (UInt128)0xDEAD_BEEF_CAFE_BABEUL * 4U;

        // When: one Philox block is generated at the high word offset.
        uint[] observed = FamilyPrng.GenerateWords(stream, wordOffset, (UInt128)4);

        // Then: the output pins both seed-key halves and high-counter words.
        Assert.Equal([0x81C7_18F0U, 0x3895_B068U, 0xFE29_9B7FU, 0x560A_3460U], observed);
    }

    /// <summary>Verifies an unaligned range crosses into the following Philox block.</summary>
    [Fact]
    public void ShouldAdvanceCounterWhenUnalignedRangeCrossesBlockBoundary()
    {
        // Given: a registered stream and an unaligned word offset at a block boundary.
        RandomStream stream = NonzeroAddressStream();

        // When: five words are generated across consecutive Philox blocks.
        uint[] observed = FamilyPrng.GenerateWords(stream, (UInt128)7, (UInt128)5);

        // Then: the range matches the retained cross-block words.
        Assert.Equal([0xDE4F_61DAU, 0xE89D_747CU, 0x423C_7FD4U, 0xF63C_DD80U, 0xF52F_A462U], observed);
    }

    /// <summary>Verifies the low counter carries into its high 32-bit word.</summary>
    [Fact]
    public void ShouldCarryIntoHighCounterWordWhenRangeCrossesLowCounterMaximum()
    {
        // Given: a registered stream and a range spanning the low-counter maximum.
        RandomStream stream = NonzeroAddressStream();

        // When: six words are generated across the counter carry.
        uint[] observed = FamilyPrng.GenerateWords(stream, (UInt128)17_179_869_182UL, (UInt128)6);

        // Then: the output matches the retained high-counter carry vector.
        Assert.Equal([0xE69F_948EU, 0x3000_B431U, 0x771A_C95CU, 0x566D_BAD2U, 0x0FAF_7B80U, 0x771E_F76AU], observed);
    }

    /// <summary>Verifies that repeated reads never alias caller-mutable output.</summary>
    [Fact]
    public void ShouldReturnFreshOutputWhenSameRangeIsGeneratedTwice()
    {
        // Given: a registered parameter stream and one fixed word range.
        RandomStream stream = ParameterStream();

        // When: the range is generated twice and the first result is mutated.
        uint[] first = FamilyPrng.GenerateWords(stream, UInt128.Zero, UInt128.One);
        uint[] second = FamilyPrng.GenerateWords(stream, UInt128.Zero, UInt128.One);
        first[0] = 0U;

        // Then: the second result remains a fresh array with the original word.
        Assert.NotSame(first, second);
        Assert.Equal(0x587B_E05DU, second[0]);
    }

    /// <summary>Verifies that an empty range may start at the largest valid u66 offset.</summary>
    [Fact]
    public void ShouldReturnEmptyFreshOutputWhenLastOffsetHasZeroCount()
    {
        // Given: the largest valid u66 word offset with a zero-length range.
        RandomStream stream = ParameterStream();
        UInt128 lastOffset = (UInt128.One << 66) - UInt128.One;

        // When: the empty boundary range is generated twice.
        uint[] first = FamilyPrng.GenerateWords(stream, lastOffset, UInt128.Zero);
        uint[] second = FamilyPrng.GenerateWords(stream, lastOffset, UInt128.Zero);

        // Then: both outputs are empty, fresh arrays.
        Assert.Empty(first);
        Assert.Empty(second);
        Assert.NotSame(first, second);
    }

    /// <summary>Verifies the exact range ending at the u66 domain boundary.</summary>
    [Fact]
    public void ShouldMatchBoundaryWordsWhenRangeEndsAtLastOffset()
    {
        // Given: a two-word range ending exactly at the u66 domain boundary.
        RandomStream stream = ParameterStream();
        UInt128 wordOffset = (UInt128.One << 66) - (UInt128)2;

        // When: the terminal words are generated from the registered stream.
        uint[] observed = FamilyPrng.GenerateWords(stream, wordOffset, (UInt128)2);

        // Then: both words match the frozen boundary vector.
        Assert.Equal([0x41A3_3495U, 0x3CA5_C064U], observed);
    }

    /// <summary>Verifies every range/capacity refusal before destination allocation.</summary>
    [Theory]
    [InlineData("addition-overflow", "wordCount", Label = "u128-addition-overflow")]
    [InlineData("offset-out-of-range", "wordOffset", Label = "u66-offset-out-of-range")]
    [InlineData("range-out-of-range", "wordCount", Label = "u66-range-out-of-range")]
    [InlineData("managed-array-too-large", "wordCount", Label = "managed-array-capacity")]
    public void ShouldRejectBeforeAllocationWhenWordRangeIsInvalid(string failureCase, string expectedParameter)
    {
        // Given: a registered stream and a range that violates arithmetic or array capacity.
        RandomStream stream = ParameterStream();
        (UInt128 wordOffset, UInt128 wordCount) = failureCase switch
        {
            "addition-overflow" => (UInt128.MaxValue, UInt128.One),
            "offset-out-of-range" => (UInt128.One << 66, UInt128.Zero),
            "range-out-of-range" => ((UInt128.One << 66) - UInt128.One, (UInt128)2),
            "managed-array-too-large" => (UInt128.Zero, (UInt128)Array.MaxLength + UInt128.One),
            _ => throw new InvalidOperationException("Unknown word-range test case."),
        };

        // When: word generation validates the range before allocation.
        RandomInputException error = Assert.Throws<RandomInputException>(() =>
            FamilyPrng.GenerateWords(stream, wordOffset, wordCount)
        );

        // Then: the refusal identifies the offending offset or count argument.
        Assert.Equal(expectedParameter, error.ParamName);
    }

    private static RandomStream ParameterStream()
    {
        return FamilyPrng.ConstructStream(0x1000_0000_0000_0000UL, 0UL);
    }

    private static RandomStream NonzeroAddressStream()
    {
        return FamilyPrng.ConstructStream(0x1000_0000_0000_0001UL, 0x0123_4567_89AB_CDEFUL);
    }
}
