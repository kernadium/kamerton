using System;
using Kamerton.Contracts.Semantics;
using Xunit;

namespace Kamerton.Educational.Tests.Protocol;

/// <summary>Verifies the shared bounded ASCII batch-identity grammar.</summary>
public sealed class BatchIdentityTests
{
    /// <summary>Verifies the shared bounded ASCII batch grammar rejects noncanonical spellings.</summary>
    /// <param name="candidate">The noncanonical batch identity under test.</param>
    [Theory]
    [InlineData("", Label = "empty")]
    [InlineData("-leading-punctuation", Label = "invalid-initial")]
    [InlineData("embedded space", Label = "invalid-ascii")]
    [InlineData("batch-é", Label = "non-ascii")]
    public void ShouldRejectWhenBatchIdentityIsNotCanonical(string candidate)
    {
        // Given: One noncanonical batch identity outside the closed ASCII grammar.

        // When: Shared batch admission validates the candidate spelling.
        // Then: BatchIdentity rejects it without normalization or fallback.
        Assert.Throws<ArgumentException>(() => BatchIdentity.Parse(candidate));
    }
}
