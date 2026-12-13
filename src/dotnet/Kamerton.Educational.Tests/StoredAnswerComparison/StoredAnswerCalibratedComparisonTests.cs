using Kamerton.TestSupport.StoredAnswerComparison;

namespace Kamerton.Educational.Tests.StoredAnswerComparison;

/// <summary>
/// Six-scenario BF16 stored-answer comparisons for dotnet_educational via kamerton_canonical.
/// </summary>
public sealed class StoredAnswerCalibratedComparisonTests : StoredAnswerCalibratedComparisonSuiteBase
{
    private static readonly EducationalScenarioRunner SharedRunner = new();

    private protected override IStoredAnswerScenarioRunner CreateRunner()
    {
        return SharedRunner;
    }
}
