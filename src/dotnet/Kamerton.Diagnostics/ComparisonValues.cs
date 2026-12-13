using System;
using System.Linq;

namespace Kamerton.Diagnostics;

/// <summary>Normwise quantities; an absent relative limit remains absent rather than becoming zero.</summary>
internal sealed record ComparisonNorms(
    double ReferenceNorm,
    double ErrorNorm,
    double AbsoluteLimit,
    double? RelativeLimit,
    double EffectiveLimit,
    double MaximumAbsoluteError,
    double MaximumFiniteRelativeError
);

/// <summary>Independent bf16 mismatch-count and non-exempt code-distance diagnostics.</summary>
internal sealed record BFloat16ComparisonCounts(
    int MismatchCount,
    ulong PermittedMismatchCount,
    int MaximumNonexemptCodeDistance
);

/// <summary>Worst-violating coordinate for conjunctive per-element or subnormal-flush failure.</summary>
internal sealed record ElementwiseViolation(
    int FlatIndex,
    ComparisonSequence<int> ElementIndex,
    double Expected,
    double Actual,
    double AbsoluteError,
    double Limit
);

/// <summary>One role's actual comparison, with no aggregate that can rescue a failed role.</summary>
internal sealed record NumericComparisonDiagnostic(
    string ComparisonId,
    bool Passed,
    ComparisonNorms Norms,
    int? FirstViolatingFlatIndex,
    BFloat16ComparisonCounts? BFloat16,
    ComparisonSequence<string> FailureReasonIds,
    double? MaxAbsLimit = null,
    ElementwiseViolation? ElementwiseViolation = null
);

/// <summary>Declared discrete gate inputs; cancellation exemptions affect only the distance rail.</summary>
internal sealed record BFloat16ComparisonInput(
    ComparisonSequence<ushort> GoldenCodes,
    ComparisonSequence<ushort> CandidateCodes,
    ulong PermittedMismatchCount,
    int MaximumNonexemptCodeDistance,
    ComparisonSequence<int> CancellationExemptFlatIndices
);

/// <summary>Closed comparison result: either explicit missing evidence or an actual independent verdict.</summary>
internal abstract record ToleranceComparisonResult
{
    private ToleranceComparisonResult() { }

    protected ToleranceComparisonResult(ToleranceComparisonResult original)
    {
        ArgumentNullException.ThrowIfNull(original);
        if (this is not ComparisonNoEvidence and not ToleranceComparisonVerdict)
        {
            throw new ArgumentException(
                "Comparison results permit only their two declared variants.",
                nameof(original)
            );
        }
    }

    internal sealed record ComparisonNoEvidence(string ReasonId, ComparisonSequence<string> DetailIds)
        : ToleranceComparisonResult
    {
        internal string Status { get; } = "no_evidence";
    }

    /// <summary>
    /// Independent ordered per-role comparisons and exact failures; absent evidence is a different result type.
    /// </summary>
    internal sealed record ToleranceComparisonVerdict(
        ComparisonSequence<NumericComparisonDiagnostic> Comparisons,
        ComparisonSequence<string> ExactFailureReasonIds
    ) : ToleranceComparisonResult
    {
        internal string Status =>
            Comparisons.Count > 0 && ExactFailureReasonIds.Count == 0 && Comparisons.All(row => row.Passed)
                ? "pass"
                : "fail";
    }
}

internal sealed record TensorComparisonGate(
    ulong PermittedMismatchCount,
    int MaximumNonexemptCodeDistance,
    ComparisonSequence<int> CancellationExemptFlatIndices
);

internal sealed record TensorComparisonContract(
    string ComparisonId,
    ComparisonSequence<ulong> Shape,
    string NumericMode,
    double ConcreteAbsoluteFloor,
    double? RelativeAccumulationLimit,
    TensorComparisonGate? BFloat16Gate
);

internal sealed record ComparisonTensor(
    string NumericMode,
    ComparisonSequence<ulong> Shape,
    ComparisonSequence<double> Values,
    ComparisonSequence<ushort>? BFloat16Codes
);
