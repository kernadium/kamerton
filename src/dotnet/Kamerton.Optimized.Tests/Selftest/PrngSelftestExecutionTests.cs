using Kamerton.Optimized.Runner;
using Kamerton.TestSupport.Selftest;
using Xunit;

namespace Kamerton.Optimized.Tests.Selftest;

/// <summary>Executes retained common PRNG inputs, never a full selftest or roster admission claim.</summary>
public sealed class PrngSelftestExecutionTests
{
    /// <summary>All three official permutations use the implementation this engine consumes.</summary>
    [Fact]
    public void ShouldEmitExactWordsWhenOfficialPermutationVectorsExecute()
    {
        // Given: the shared fixture owns the authenticated inputs and independent expected words.
        // When: this engine's consumed Philox implementation executes the complete fixture.
        // Then: the shared check compares every emitted word, retaining the exact vector count.
        PrngSelftestAssertions.RunPermutationKat(PrngSelftestExecution.ExecutePermutation);
    }

    /// <summary>All four retained word pairs pass the actual admitted normal provider.</summary>
    [Fact]
    public void ShouldEmitExactBinary32WordsWhenRetainedNormalVectorsExecute()
    {
        // Given: the shared fixture owns the retained pairs and independent binary32 KAT bytes.
        // When: this engine's admitted normal provider executes the complete fixture.
        // Then: the shared check compares every emitted word, retaining the exact vector count.
        PrngSelftestAssertions.RunNormalKat(PrngSelftestExecution.ExecuteNormal);
    }
}
