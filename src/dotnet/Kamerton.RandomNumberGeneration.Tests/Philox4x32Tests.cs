using Xunit;
using Xunit.v3;

[assembly: Parallelization(MaxThreads = 8)]

namespace Kamerton.RandomNumberGeneration.Tests;

/// <summary>Verifies the exact family-shared PRNG-001 permutation.</summary>
public sealed class Philox4x32Tests
{
    /// <summary>Verifies all three published Random123 vectors retained by PRNG-001.</summary>
    [Theory]
    [InlineData(0U, 0U, 0U, 0U, 0U, 0U, 0x6627_E8D5U, 0xE169_C58DU, 0xBC57_AC4CU, 0x9B00_DBD8U, Label = "zero-vector")]
    [InlineData(
        uint.MaxValue,
        uint.MaxValue,
        uint.MaxValue,
        uint.MaxValue,
        uint.MaxValue,
        uint.MaxValue,
        0x408F_276DU,
        0x41C8_3B0EU,
        0xA20B_C7C6U,
        0x6D54_51FDU,
        Label = "all-ones-vector"
    )]
    [InlineData(
        0x243F_6A88U,
        0x85A3_08D3U,
        0x1319_8A2EU,
        0x0370_7344U,
        0xA409_3822U,
        0x299F_31D0U,
        0xD16C_FE09U,
        0x94FD_CCEBU,
        0x5001_E420U,
        0x2412_6EA1U,
        Label = "pi-derived-vector"
    )]
    public void ShouldMatchPublishedWordsWhenOfficialVectorIsApplied(
        uint counterZero,
        uint counterOne,
        uint counterTwo,
        uint counterThree,
        uint keyZero,
        uint keyOne,
        uint expectedZero,
        uint expectedOne,
        uint expectedTwo,
        uint expectedThree
    )
    {
        // Given: an official Random123 counter, key, and expected four-word vector.
        PhiloxCounter counter = new(counterZero, counterOne, counterTwo, counterThree);
        PhiloxKey key = new(keyZero, keyOne);
        PhiloxWords expected = new(expectedZero, expectedOne, expectedTwo, expectedThree);

        // When: the shared Philox4x32-10 permutation is applied.
        PhiloxWords observed = Philox4x32.Generate(counter, key);

        // Then: all generated words match the published vector.
        Assert.Equal(expected, observed);
    }
}
