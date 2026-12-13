using System.Linq;
using ToleranceComparisonVerdict = Kamerton.Diagnostics.ToleranceComparisonResult.ToleranceComparisonVerdict;

namespace Kamerton.Diagnostics.Selftest;

/// <summary>Private ordered execution results, not a public report or an engine admission.</summary>
internal sealed record SelftestExecutionRowResult(
    string FixtureId,
    bool? ExactBytesMatch,
    ComparisonSequence<ToleranceComparisonResult> NumericalComparisons
)
{
    internal ComparisonSequence<SelftestContentIdentity> ExpectedIdentities { get; init; } = new([]);
    internal ComparisonSequence<SelftestContentIdentity> ObservedIdentities { get; init; } = new([]);

    internal bool Passed =>
        ExactBytesMatch
        ?? (
            NumericalComparisons.Count != 0
            && NumericalComparisons.All(result =>
                result is ToleranceComparisonVerdict verdict
                && verdict.Comparisons.Count != 0
                && verdict.Status == "pass"
            )
        );
}

/// <summary>Ordered actual payload identities and comparison outcomes captured before source disposal.</summary>
internal sealed record SelftestNumericalExecutionResult(
    ComparisonSequence<ToleranceComparisonResult> Comparisons,
    ComparisonSequence<SelftestContentIdentity> Expected,
    ComparisonSequence<SelftestContentIdentity> Observed
);

/// <summary>Complete private execution aggregate; missing evidence cannot be rescued by another passing row.</summary>
internal sealed record SelftestExecutionResult(ComparisonSequence<SelftestExecutionRowResult> Rows)
{
    internal bool Passed => Rows.Count != 0 && Rows.All(row => row.Passed);
}
