using System;
using ComparisonNoEvidence = Kamerton.Diagnostics.ToleranceComparisonResult.ComparisonNoEvidence;

namespace Kamerton.Diagnostics;

/// <summary>Exact reviewed catalog input, separate from any observed candidate values.</summary>
internal sealed record EnvelopeReviewEvidence(string EvidenceId, string EvidenceSha256);

internal sealed record AdmittedFunctionEnvelope(string FunctionFamily, string EvaluationDtype, double MaximumErrorUlps);

internal sealed record AdmittedElementaryRoute(
    string CatalogRouteId,
    string ImplementationIdentity,
    ComparisonSequence<AdmittedFunctionEnvelope> FunctionEnvelopes,
    ComparisonSequence<EnvelopeReviewEvidence> ReviewEvidence
);

internal sealed record ElementaryEnvelopeCatalog(
    string AssetVersion,
    string CatalogSeriesId,
    string ToleranceDecisionId,
    string? PredecessorCatalogSha256,
    ComparisonSequence<AdmittedElementaryRoute> Routes
);

internal sealed record ElementaryUlpCoefficient(
    string EvaluationDtype,
    double ResultQuantumNorm,
    double PropagationCoefficient,
    double AbsoluteContributionPerUlp
);

internal sealed record ElementaryRouteRequirement(
    string RequirementId,
    string RouteId,
    string FunctionFamily,
    string TargetComparisonId,
    ComparisonSequence<ElementaryUlpCoefficient> UlpCoefficients,
    string CatalogSeriesId,
    string PhysicalReasonId,
    string? BaseFloorOverlapReasonId
);

internal sealed record ElementaryRouteBinding(string RequirementId, string CatalogRouteId);

internal sealed record ResolvedRouteContribution(
    string RequirementId,
    string TargetComparisonId,
    string CatalogRouteId,
    string EvaluationDtype,
    double MaximumErrorUlps,
    double AbsoluteContribution,
    string? BaseFloorOverlapReasonId
);

internal sealed record ComparisonAbsoluteBound(
    string ComparisonId,
    double EffectiveAbsoluteFloor,
    double RouteAbsoluteSubtotal
);

/// <summary>Exactly resolved bounds or retained missing evidence; neither case supplies a default bound.</summary>
internal abstract record EffectiveBoundsResolution
{
    private EffectiveBoundsResolution() { }

    // Records expose a protected copy constructor. Keep that route closed as well as ordinary construction.
    protected EffectiveBoundsResolution(EffectiveBoundsResolution original)
    {
        ArgumentNullException.ThrowIfNull(original);
        if (this is not ResolvedEffectiveBounds and not UnresolvedEffectiveBounds)
        {
            throw new ArgumentException("Effective bounds permit only their two declared variants.", nameof(original));
        }
    }

    internal sealed record ResolvedEffectiveBounds(
        ComparisonSequence<ComparisonAbsoluteBound> Bounds,
        ComparisonSequence<ResolvedRouteContribution> RouteContributions,
        ComparisonSequence<string> ConservativeOverlapReasonIds
    ) : EffectiveBoundsResolution;

    internal sealed record UnresolvedEffectiveBounds(ComparisonNoEvidence Evidence) : EffectiveBoundsResolution;
}
