using System;
using Kamerton.RandomNumberGeneration;
using Xunit;

namespace Kamerton.TestSupport.Parameter;

/// <summary>
/// Shared PRNG-001 bounded-normal address-schedule tests; each engine supplies its own address derivation call.
/// </summary>
public abstract class NormalSamplerAddressSuite
{
    /// <summary>Derives the bounded-normal stream, counter, and lane pair with the engine's sampler.</summary>
    internal abstract (ulong StreamId, ulong BlockCounter, int FirstLane, int SecondLane) DeriveAddress(
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        uint samplerAttempt
    );

    /// <summary>Verifies both lane parities and the next stream-pair transition.</summary>
    [Theory]
    [InlineData(0U, 0x1800_0000_0000_0380UL, 0, 1, Label = "first-parity")]
    [InlineData(1U, 0x1800_0000_0000_0380UL, 2, 3, Label = "second-parity")]
    [InlineData(2U, 0x1800_0000_0000_0381UL, 0, 1, Label = "next-stream")]
    public void ShouldUseAttemptPairAndLaneParityWhenAddressIsDerived(
        uint samplerAttempt,
        ulong expectedStreamId,
        int expectedFirstLane,
        int expectedSecondLane
    )
    {
        // Given: A registered matrix ordinal and element index.
        const ulong RandomMatrixOrdinal = 7UL;
        const ulong ElementIndex = 11UL;

        // When: The sampler derives the address for the selected attempt.
        (ulong streamId, ulong blockCounter, int firstLane, int secondLane) = DeriveAddress(
            RandomMatrixOrdinal,
            ElementIndex,
            samplerAttempt
        );

        // Then: Stream, counter, and lane parity match the finite address map.
        Assert.Equal(expectedStreamId, streamId);
        Assert.Equal(ElementIndex, blockCounter);
        Assert.Equal(expectedFirstLane, firstLane);
        Assert.Equal(expectedSecondLane, secondLane);
    }

    /// <summary>Verifies the last matrix, element, and attempt remain representable.</summary>
    [Fact]
    public void ShouldMapLastRegisteredCoordinateWhenMaximumAddressIsDerived()
    {
        // Given: The maximum registered matrix, element, and sampler-attempt coordinate.
        const ulong RandomMatrixOrdinal = 300_000_001UL;
        const ulong ElementIndex = ulong.MaxValue;
        const uint SamplerAttempt = 255U;

        // When: The sampler derives the boundary address.
        (ulong streamId, ulong blockCounter, int firstLane, int secondLane) = DeriveAddress(
            RandomMatrixOrdinal,
            ElementIndex,
            SamplerAttempt
        );

        // Then: The maximum coordinate maps to its exact stream, counter, and lanes.
        Assert.Equal(0x1800_0008_F0D1_80FFUL, streamId);
        Assert.Equal(ElementIndex, blockCounter);
        Assert.Equal(2, firstLane);
        Assert.Equal(3, secondLane);
    }

    /// <summary>Verifies that neither matrix nor attempt domains silently widen.</summary>
    [Theory]
    [InlineData(300_000_002UL, 0U, "randomMatrixOrdinal", Label = "matrix-after-maximum")]
    [InlineData(0UL, 256U, "samplerAttempt", Label = "attempt-after-window")]
    public void ShouldRejectCoordinateWhenAddressIsOutsideDomain(
        ulong randomMatrixOrdinal,
        uint samplerAttempt,
        string expectedParameterName
    )
    {
        // Given: A matrix ordinal or sampler attempt just outside its finite domain.
        const ulong ElementIndex = 0UL;

        // When: The sampler attempts to derive the invalid address.
        RandomInputException error = Assert.Throws<RandomInputException>(() =>
            DeriveAddress(randomMatrixOrdinal, ElementIndex, samplerAttempt)
        );

        // Then: Address derivation refuses and names the out-of-domain coordinate.
        Assert.Equal(expectedParameterName, error.ParamName);
        Assert.Contains("outside", error.Message, StringComparison.Ordinal);
    }
}
