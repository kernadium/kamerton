using System;
using System.Collections.Generic;
using System.Linq;
using ComparisonNoEvidence = Kamerton.Diagnostics.ToleranceComparisonResult.ComparisonNoEvidence;
using ResolvedEffectiveBounds = Kamerton.Diagnostics.EffectiveBoundsResolution.ResolvedEffectiveBounds;
using UnresolvedEffectiveBounds = Kamerton.Diagnostics.EffectiveBoundsResolution.UnresolvedEffectiveBounds;

namespace Kamerton.Diagnostics;

/// <summary>Resolves frozen generated functions using only reviewed catalog inputs, never candidate results.</summary>
internal static class ElementaryRouteResolution
{
    internal static EffectiveBoundsResolution Resolve(
        IReadOnlyDictionary<string, double> concreteAbsoluteFloors,
        ComparisonSequence<ElementaryRouteRequirement> requirements,
        ComparisonSequence<ElementaryRouteBinding> bindings,
        ElementaryEnvelopeCatalog catalog
    )
    {
        ElementaryRouteValidation.Catalog(catalog);
        if (concreteAbsoluteFloors.Count == 0 || concreteAbsoluteFloors.Keys.Any(string.IsNullOrEmpty))
        {
            throw new ArgumentException("Elementary resolution requires nonempty identified concrete floors.");
        }
        foreach (double floor in concreteAbsoluteFloors.Values)
        {
            DirectedBounds.RequireNonnegative(floor);
        }
        ElementaryRouteRequirement[] ordered =
        [
            .. requirements.OrderBy(row => row.RequirementId, ComparisonIdentifierOrder.Bytewise),
        ];
        foreach (ElementaryRouteRequirement requirement in ordered)
        {
            ElementaryRouteValidation.Requirement(requirement);
            if (!concreteAbsoluteFloors.ContainsKey(requirement.TargetComparisonId))
            {
                throw new ArgumentException("Elementary route target has no concrete floor.");
            }
        }
        if (ordered.Select(row => row.RequirementId).Distinct(StringComparer.Ordinal).Count() != ordered.Length)
        {
            throw new ArgumentException("Elementary requirement IDs must be unique.");
        }
        Dictionary<string, string> bound = CaptureBindings(bindings, ordered);
        Dictionary<string, AdmittedElementaryRoute> admitted = catalog.Routes.ToDictionary(
            route => route.CatalogRouteId,
            StringComparer.Ordinal
        );
        List<string> unresolved = [];
        List<ResolvedRouteContribution> contributions = [];
        foreach (ElementaryRouteRequirement requirement in ordered)
        {
            ResolvedRouteContribution? selection = Select(requirement, bound, admitted);
            if (selection is null)
            {
                unresolved.Add(requirement.RequirementId);
            }
            else
            {
                contributions.Add(selection);
            }
        }
        return unresolved.Count > 0
            ? new UnresolvedEffectiveBounds(
                new ComparisonNoEvidence(
                    "unresolved_elementary_function_envelope",
                    new ComparisonSequence<string>(unresolved)
                )
            )
            : Compose(concreteAbsoluteFloors, contributions);
    }

    private static Dictionary<string, string> CaptureBindings(
        ComparisonSequence<ElementaryRouteBinding> bindings,
        ElementaryRouteRequirement[] requirements
    )
    {
        HashSet<string> identifiers = new(requirements.Select(row => row.RequirementId), StringComparer.Ordinal);
        Dictionary<string, string> bound = [with(StringComparer.Ordinal)];
        foreach (ElementaryRouteBinding binding in bindings)
        {
            if (
                string.IsNullOrEmpty(binding.RequirementId)
                || string.IsNullOrEmpty(binding.CatalogRouteId)
                || !identifiers.Contains(binding.RequirementId)
                || !bound.TryAdd(binding.RequirementId, binding.CatalogRouteId)
            )
            {
                throw new ArgumentException(
                    "Elementary route bindings must be identified, unique and target declared requirements."
                );
            }
        }
        return bound;
    }

    private static ResolvedRouteContribution? Select(
        ElementaryRouteRequirement requirement,
        Dictionary<string, string> bound,
        Dictionary<string, AdmittedElementaryRoute> admitted
    )
    {
        if (
            !bound.TryGetValue(requirement.RequirementId, out string? routeId)
            || !admitted.TryGetValue(routeId, out AdmittedElementaryRoute? route)
        )
        {
            return null;
        }
        AdmittedFunctionEnvelope? envelope = route.FunctionEnvelopes.SingleOrDefault(row =>
            row.FunctionFamily == requirement.FunctionFamily
        );
        ElementaryUlpCoefficient? coefficient = envelope is null
            ? null
            : requirement.UlpCoefficients.SingleOrDefault(row => row.EvaluationDtype == envelope.EvaluationDtype);
        return envelope is null || coefficient is null
            ? null
            : new ResolvedRouteContribution(
                requirement.RequirementId,
                requirement.TargetComparisonId,
                routeId,
                envelope.EvaluationDtype,
                envelope.MaximumErrorUlps,
                DirectedBounds.Product(coefficient.AbsoluteContributionPerUlp, envelope.MaximumErrorUlps),
                requirement.BaseFloorOverlapReasonId
            );
    }

    private static ResolvedEffectiveBounds Compose(
        IReadOnlyDictionary<string, double> concrete,
        List<ResolvedRouteContribution> contributions
    )
    {
        Dictionary<string, double> effective = concrete.ToDictionary(StringComparer.Ordinal);
        Dictionary<string, double> subtotals = concrete.Keys.ToDictionary(key => key, _ => 0.0, StringComparer.Ordinal);
        foreach (ResolvedRouteContribution contribution in contributions)
        {
            string target = contribution.TargetComparisonId;
            effective[target] = DirectedBounds.Sum(effective[target], contribution.AbsoluteContribution);
            subtotals[target] = DirectedBounds.Sum(subtotals[target], contribution.AbsoluteContribution);
        }
        ComparisonSequence<ComparisonAbsoluteBound> bounds = new(
            effective
                .Keys.Order(ComparisonIdentifierOrder.Bytewise)
                .Select(key => new ComparisonAbsoluteBound(key, effective[key], subtotals[key]))
        );
        ComparisonSequence<string> overlaps = new(
            contributions
                .Select(row => row.BaseFloorOverlapReasonId)
                .OfType<string>()
                .Distinct(StringComparer.Ordinal)
                .Order(ComparisonIdentifierOrder.Bytewise)
        );
        return new ResolvedEffectiveBounds(
            bounds,
            new ComparisonSequence<ResolvedRouteContribution>(contributions),
            overlaps
        );
    }
}
