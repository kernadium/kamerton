using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Cohorts;

/// <summary>Verifies request-local complete-cohort freeze selection.</summary>
public sealed class FreezeSelectionTests
{
    /// <summary>Verifies an empty selection means every complete cohort is active.</summary>
    [Fact]
    public void ShouldKeepEveryCohortActiveWhenSelectionIsEmpty()
    {
        // Given: an empty request-local selection for the exact eleven-cohort graph
        OptimizerCohortLayout layout = CreateElevenCohortLayout();

        // When: the immutable selection is captured without any ordinal strings
        FreezeSelection selection = FreezeSelection.Create(layout, []);

        // Then: both ends of the closed ordinal range are active and not frozen
        Assert.True(selection.IsActive(0));
        Assert.True(selection.IsActive(10));
        Assert.False(selection.IsFrozen(0));
        Assert.False(selection.IsFrozen(10));
    }

    /// <summary>Verifies captured membership cannot follow later caller mutation.</summary>
    [Fact]
    public void ShouldRetainCanonicalMembershipWhenSourceArrayChanges()
    {
        // Given: a sorted selection whose mutable caller array names three complete cohorts
        OptimizerCohortLayout layout = CreateElevenCohortLayout();
        string[] ordinalTexts = ["4", "6", "10"];
        FreezeSelection selection = FreezeSelection.Create(layout, ordinalTexts);

        // When: the caller replaces every source entry after construction
        ordinalTexts[0] = "0";
        ordinalTexts[1] = "1";
        ordinalTexts[2] = "2";

        // Then: the selection retains only its originally authenticated membership
        Assert.True(selection.IsFrozen(4));
        Assert.True(selection.IsFrozen(6));
        Assert.True(selection.IsFrozen(10));
        Assert.True(selection.IsActive(0));
        Assert.True(selection.IsActive(1));
        Assert.True(selection.IsActive(2));
    }

    /// <summary>Verifies noncanonical decimal grammar is refused before selection.</summary>
    /// <param name="ordinalText">The invalid requested ordinal spelling.</param>
    [Theory]
    [InlineData(null, Label = "null-string")]
    [InlineData("", Label = "empty-string")]
    [InlineData("01", Label = "leading-zero")]
    [InlineData("+1", Label = "plus-sign")]
    [InlineData(" 1", Label = "leading-space")]
    [InlineData("1.0", Label = "decimal-point")]
    [InlineData("١", Label = "non-ascii-digit")]
    public void ShouldRefuseSelectionWhenOrdinalGrammarIsNoncanonical(string? ordinalText)
    {
        // Given: an eleven-cohort graph and one spelling outside canonical ASCII unsigned decimal
        OptimizerCohortLayout layout = CreateElevenCohortLayout();
        string[] ordinalTexts = [ordinalText!];

        // When: the request-local selection boundary decodes the spelling
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            FreezeSelection.Create(layout, ordinalTexts)
        );

        // Then: the invalid grammar is identified without coercion or defaulting
        Assert.Contains("canonical unsigned-decimal", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies ordinal order and uniqueness are authenticated exactly.</summary>
    /// <param name="firstOrdinal">The first requested ordinal.</param>
    /// <param name="secondOrdinal">The second requested ordinal.</param>
    [Theory]
    [InlineData("2", "1", Label = "descending-pair")]
    [InlineData("1", "1", Label = "duplicate-pair")]
    public void ShouldRefuseSelectionWhenOrdinalsAreNotSortedUnique(string firstOrdinal, string secondOrdinal)
    {
        // Given: an eleven-cohort graph and a canonical pair with invalid numeric ordering
        OptimizerCohortLayout layout = CreateElevenCohortLayout();

        // When: the pair is captured as one complete request-local selection
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            FreezeSelection.Create(layout, [firstOrdinal, secondOrdinal])
        );

        // Then: the boundary refuses rather than sorting or deduplicating the request
        Assert.Contains("sorted and unique", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies every selected ordinal is strictly below the cohort count.</summary>
    /// <param name="ordinalText">The canonical but out-of-range requested ordinal.</param>
    [Theory]
    [InlineData("11", Label = "equal-to-count")]
    [InlineData("18446744073709551615", Label = "uint64-maximum")]
    [InlineData("18446744073709551616", Label = "above-uint64-maximum")]
    public void ShouldRefuseSelectionWhenOrdinalIsOutsideCohortCount(string ordinalText)
    {
        // Given: an eleven-cohort graph and a canonical ordinal at or beyond its upper bound
        OptimizerCohortLayout layout = CreateElevenCohortLayout();

        // When: the complete-cohort selection authenticates its graph-relative bounds
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            FreezeSelection.Create(layout, [ordinalText])
        );

        // Then: the out-of-range ordinal is refused before any query can observe it
        Assert.Contains("less than the cohort count", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies membership queries cannot leave the authenticated ordinal range.</summary>
    [Fact]
    public void ShouldRefuseQueryWhenOrdinalIsOutsideSelectionLayout()
    {
        // Given: an empty selection authenticated for exactly eleven cohorts
        FreezeSelection selection = FreezeSelection.Create(CreateElevenCohortLayout(), []);

        // When: the first ordinal outside that graph is queried
        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(() => selection.IsActive(11));

        // Then: the offending update-cohort ordinal is named explicitly
        Assert.Equal("updateCohortOrdinal", error.ParamName);
    }

    internal static OptimizerCohortLayout CreateElevenCohortLayout()
    {
        ModelConfiguration configuration = new(
            inputWidth: 2,
            modelWidth: 2,
            intermediateWidth: 3,
            blockCount: 1,
            outputWidth: 2,
            outputBias: true,
            rmsEpsilon: 1.0E-6
        );
        return OptimizerCohortLayout.Create(ParameterShapePlan.Create(configuration));
    }
}
