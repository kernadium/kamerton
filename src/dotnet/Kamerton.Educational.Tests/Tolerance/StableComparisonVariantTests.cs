using System;
using Kamerton.Diagnostics;
using Xunit;
using ComparisonNoEvidence = Kamerton.Diagnostics.ToleranceComparisonResult.ComparisonNoEvidence;
using ResolvedEffectiveBounds = Kamerton.Diagnostics.EffectiveBoundsResolution.ResolvedEffectiveBounds;
using ToleranceComparisonVerdict = Kamerton.Diagnostics.ToleranceComparisonResult.ToleranceComparisonVerdict;
using UnresolvedEffectiveBounds = Kamerton.Diagnostics.EffectiveBoundsResolution.UnresolvedEffectiveBounds;

namespace Kamerton.Educational.Tests.Tolerance;

/// <summary>
/// Stable records retain value equality while refusing an undeclared variant through their copy route.
/// </summary>
public sealed class StableComparisonVariantTests
{
    /// <summary>Both bounds variants preserve immutable payload/value equality through a normal record copy.</summary>
    /// <param name="resolved">Which declared variant is copied.</param>
    [Theory]
    [InlineData(true, Label = "resolved-record-copy")]
    [InlineData(false, Label = "unresolved-record-copy")]
    public void ShouldPreserveEqualityWhenADeclaredBoundsVariantIsCopied(bool resolved)
    {
        // Given: either lawful bounds variant.
        EffectiveBoundsResolution original = resolved
            ? new ResolvedEffectiveBounds(new([new("tensor", 0, 0)]), new([]), new([]))
            : new UnresolvedEffectiveBounds(new ComparisonNoEvidence("unresolved", new(["route"])));
        // When: ordinary stable record syntax copies the value.
        EffectiveBoundsResolution copied = original with { };
        // Then: the payload and structural equality are unchanged, without sharing the record instance.
        Assert.NotSame(original, copied);
        Assert.Equal(original, copied);
        Assert.Equal(original.GetHashCode(), copied.GetHashCode());
    }

    /// <summary>Both result variants preserve immutable payload/value equality through a normal record copy.</summary>
    /// <param name="verdict">Which declared result variant is copied.</param>
    [Theory]
    [InlineData(true, Label = "verdict-record-copy")]
    [InlineData(false, Label = "no-evidence-record-copy")]
    public void ShouldPreserveEqualityWhenADeclaredComparisonVariantIsCopied(bool verdict)
    {
        // Given: either lawful result variant.
        ToleranceComparisonResult original = verdict
            ? new ToleranceComparisonVerdict(new([]), new(["exact_failure"]))
            : new ComparisonNoEvidence("unresolved", new(["route"]));
        // When: ordinary stable record syntax copies the value.
        ToleranceComparisonResult copied = original with { };
        // Then: equality and payload identity are retained.
        Assert.NotSame(original, copied);
        Assert.Equal(original, copied);
        Assert.Equal(original.GetHashCode(), copied.GetHashCode());
    }

    /// <summary>The protected copy-constructor requirement of records cannot open either declared family.</summary>
    /// <param name="bounds">Whether the attempted extra variant targets bounds rather than comparison results.</param>
    [Theory]
    [InlineData(true, Label = "undeclared-bounds-variant")]
    [InlineData(false, Label = "undeclared-comparison-variant")]
    public void ShouldRefuseExtensionWhenAnUndeclaredRecordUsesTheCopyConstructor(bool bounds)
    {
        // Given: a legitimate source payload for a deliberately undeclared subtype.
        // When: that subtype attempts construction through the otherwise protected record-copy seam.
        // Then: it refuses before an invalid variant can reach comparison or serialization.
        if (bounds)
        {
            Assert.Throws<ArgumentException>(() =>
                new UndeclaredBounds(new UnresolvedEffectiveBounds(new("unresolved", new([]))))
            );
        }
        else
        {
            Assert.Throws<ArgumentException>(() =>
                new UndeclaredComparison(new ComparisonNoEvidence("unresolved", new([])))
            );
        }
    }

    private sealed record UndeclaredBounds : EffectiveBoundsResolution
    {
        internal UndeclaredBounds(EffectiveBoundsResolution source)
            : base(source) { }
    }

    private sealed record UndeclaredComparison : ToleranceComparisonResult
    {
        internal UndeclaredComparison(ToleranceComparisonResult source)
            : base(source) { }
    }
}
