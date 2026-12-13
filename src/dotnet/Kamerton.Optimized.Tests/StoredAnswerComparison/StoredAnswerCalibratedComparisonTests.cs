using Kamerton.TestSupport.StoredAnswerComparison;

namespace Kamerton.Optimized.Tests.StoredAnswerComparison;

/// <summary>
/// Six-scenario BF16 stored-answer comparisons for dotnet_optimized via kamerton_canonical.
/// </summary>
public sealed class StoredAnswerCalibratedComparisonTests : StoredAnswerCalibratedComparisonSuiteBase
{
    private static readonly OptimizedScenarioRunner SharedRunner = new();

    private protected override IStoredAnswerScenarioRunner CreateRunner()
    {
        return SharedRunner;
    }
}
