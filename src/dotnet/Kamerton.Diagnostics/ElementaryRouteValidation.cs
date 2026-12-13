using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Diagnostics;

/// <summary>Selected TOL-001 record validation; never admits a new engine route.</summary>
internal static class ElementaryRouteValidation
{
    internal const string Series = "tol001_elementary_envelopes_v1";

    internal static void Requirement(ElementaryRouteRequirement requirement)
    {
        RequireRequirementHeader(requirement);
        RequireSortedUnique(requirement.UlpCoefficients.Select(coefficient => coefficient.EvaluationDtype));
        foreach (ElementaryUlpCoefficient coefficient in requirement.UlpCoefficients)
        {
            RequireCoefficient(coefficient);
        }
    }

    private static void RequireRequirementHeader(ElementaryRouteRequirement requirement)
    {
        if (
            string.IsNullOrEmpty(requirement.RequirementId)
            || !Identifier(requirement.RouteId)
            || !Identifier(requirement.TargetComparisonId)
            || !Family(requirement.FunctionFamily)
            || requirement.CatalogSeriesId != Series
            || requirement.PhysicalReasonId != "elementary_function_route_envelope"
            || requirement.UlpCoefficients.Count == 0
        )
        {
            throw new ArgumentException(
                "Elementary route requirement metadata violates the selected TOL-001 contract."
            );
        }
        if (requirement.BaseFloorOverlapReasonId is string overlap && !Identifier(overlap))
        {
            throw new ArgumentException("Elementary base-floor overlap reason is malformed.");
        }
    }

    private static void RequireCoefficient(ElementaryUlpCoefficient coefficient)
    {
        if (!Dtype(coefficient.EvaluationDtype))
        {
            throw new ArgumentException("Elementary route coefficient evaluation dtype is unsupported.");
        }
        DirectedBounds.RequireNonnegative(coefficient.AbsoluteContributionPerUlp);
        if (
            coefficient.AbsoluteContributionPerUlp
            != DirectedBounds.Product(coefficient.ResultQuantumNorm, coefficient.PropagationCoefficient)
        )
        {
            throw new ArgumentException("Elementary per-ULP coefficient is not the exact directed-up product.");
        }
    }

    internal static void Catalog(ElementaryEnvelopeCatalog catalog)
    {
        RequireCatalogHeader(catalog);
        HashSet<string> routes = [with(StringComparer.Ordinal)];
        foreach (AdmittedElementaryRoute route in catalog.Routes)
        {
            RequireRoute(route);
            if (!routes.Add(route.CatalogRouteId))
            {
                throw new ArgumentException("Elementary envelope catalog route IDs must be unique.");
            }
        }
        if (catalog.Routes[0] != SeedRoute() || catalog.PredecessorCatalogSha256 is null && catalog.Routes.Count != 1)
        {
            throw new ArgumentException(
                "Elementary envelope catalog must retain the exact reviewed canonical seed route."
            );
        }
    }

    private static void RequireCatalogHeader(ElementaryEnvelopeCatalog catalog)
    {
        if (
            catalog.AssetVersion != "tol001_elementary_envelope_catalog_v1"
            || catalog.CatalogSeriesId != Series
            || catalog.ToleranceDecisionId != "TOL-001"
            || catalog.PredecessorCatalogSha256 is string predecessor && !Digest(predecessor)
            || catalog.Routes.Count == 0
        )
        {
            throw new ArgumentException("Elementary envelope catalog header violates the selected TOL-001 contract.");
        }
    }

    private static void RequireRoute(AdmittedElementaryRoute route)
    {
        if (
            !Identifier(route.CatalogRouteId)
            || !Identifier(route.ImplementationIdentity)
            || route.FunctionEnvelopes.Count == 0
            || route.ReviewEvidence.Count == 0
        )
        {
            throw new ArgumentException(
                "Elementary envelope route identities, functions and review evidence must be complete and unique."
            );
        }
        RequireSortedUnique(route.FunctionEnvelopes.Select(envelope => envelope.FunctionFamily));
        foreach (AdmittedFunctionEnvelope envelope in route.FunctionEnvelopes)
        {
            if (!Family(envelope.FunctionFamily) || !Dtype(envelope.EvaluationDtype))
            {
                throw new ArgumentException("Elementary function envelope metadata is unsupported.");
            }
            DirectedBounds.RequireNonnegative(envelope.MaximumErrorUlps);
        }
        RequireSortedUnique(route.ReviewEvidence.Select(evidence => evidence.EvidenceId));
        if (
            route.ReviewEvidence.Any(evidence =>
                string.IsNullOrEmpty(evidence.EvidenceId) || !Digest(evidence.EvidenceSha256)
            )
        )
        {
            throw new ArgumentException("Elementary envelope review evidence identities are malformed.");
        }
    }

    internal static AdmittedElementaryRoute SeedRoute()
    {
        return new AdmittedElementaryRoute(
            "canonical_strict_math_v1",
            "mpmath_1_3_0_dual_256_512_binary32_rne_v1",
            new ComparisonSequence<AdmittedFunctionEnvelope>([
                new("division", "binary32", 0.5),
                new("log", "binary32", 0.5),
                new("sqrt", "binary32", 0.5),
            ]),
            new ComparisonSequence<EnvelopeReviewEvidence>([
                new(
                    "binary32-division-and-square-root-correctly-rounded",
                    "70597e761485c0ded664a92d20d61507912a3efe8d97a30342df4853ed0981f4"
                ),
                new(
                    "binary32-log-checked-at-two-precisions",
                    "d4b25fd8970ba65f1ccc5f568d23b20ed15196a9c1d56dd8fa68584f7f4f62b1"
                ),
            ])
        );
    }

    private static void RequireSortedUnique(IEnumerable<string> source)
    {
        string[] values = [.. source];
        if (!values.SequenceEqual(values.Distinct(StringComparer.Ordinal).Order(ComparisonIdentifierOrder.Bytewise)))
        {
            throw new ArgumentException(
                "Elementary coefficient, function and review identifiers must be sorted and unique."
            );
        }
    }

    private static bool Family(string value)
    {
        return value is "division" or "exp" or "log" or "reciprocal" or "sqrt";
    }

    private static bool Dtype(string value)
    {
        return value is "binary32" or "binary64";
    }

    private static bool Identifier(string value)
    {
        return SelftestComparisonRecords.IsIdentifier(value);
    }

    private static bool Digest(string value)
    {
        return value.Length == 64 && value.All(character => character is >= 'a' and <= 'f' or >= '0' and <= '9');
    }
}
