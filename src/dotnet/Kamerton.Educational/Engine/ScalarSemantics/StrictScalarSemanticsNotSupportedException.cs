using System;

namespace Kamerton.Educational.Engine.ScalarSemantics;

/// <summary>Raised when dotnet_educational's executed scalar witness battery refuses strict normal math.</summary>
internal sealed class StrictScalarSemanticsNotSupportedException : InvalidOperationException
{
    private const string Explanation = "The execution environment failed the strict scalar-semantics witness battery.";

    internal StrictScalarSemanticsNotSupportedException(StrictScalarSemanticsAssessment assessment)
        : base(RequireFailure(assessment))
    {
        Assessment = assessment;
    }

    internal StrictScalarSemanticsAssessment Assessment { get; }

    private static string RequireFailure(StrictScalarSemanticsAssessment assessment)
    {
        ArgumentNullException.ThrowIfNull(assessment);
        return !assessment.IsSupported
            ? Explanation
            : throw new ArgumentException(
                "A strict scalar-semantics rejection requires failed evidence.",
                nameof(assessment)
            );
    }
}
