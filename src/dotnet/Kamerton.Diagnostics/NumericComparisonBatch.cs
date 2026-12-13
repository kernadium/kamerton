using System;
using System.Collections.Generic;
using System.Linq;
using ComparisonNoEvidence = Kamerton.Diagnostics.ToleranceComparisonResult.ComparisonNoEvidence;
using ResolvedEffectiveBounds = Kamerton.Diagnostics.EffectiveBoundsResolution.ResolvedEffectiveBounds;
using ToleranceComparisonVerdict = Kamerton.Diagnostics.ToleranceComparisonResult.ToleranceComparisonVerdict;
using UnresolvedEffectiveBounds = Kamerton.Diagnostics.EffectiveBoundsResolution.UnresolvedEffectiveBounds;

namespace Kamerton.Diagnostics;

/// <summary>
/// Complete declared role closure, exact tensor metadata, then ordered independent selected predicates.
/// </summary>
internal static class NumericComparisonBatch
{
    internal static ToleranceComparisonResult Compare(
        ComparisonSequence<TensorComparisonContract> contracts,
        IReadOnlyDictionary<string, ComparisonTensor> golden,
        IReadOnlyDictionary<string, ComparisonTensor> candidate,
        EffectiveBoundsResolution resolution,
        ComparisonSequence<string> exactFailures
    )
    {
        RequireResolution(resolution);
        RequireContracts(contracts);
        if (exactFailures.Count > 0)
        {
            return new ToleranceComparisonVerdict(new([]), exactFailures);
        }
        string[] identifiers = [.. contracts.Select(row => row.ComparisonId)];
        string[] closure =
        [
            .. Closure(identifiers, golden.Keys, "golden"),
            .. Closure(identifiers, candidate.Keys, "candidate"),
        ];
        if (closure.Length > 0)
        {
            return new ComparisonNoEvidence("comparison_role_closure", new ComparisonSequence<string>(closure));
        }
        List<string> problems = [];
        foreach (TensorComparisonContract contract in contracts)
        {
            RequireTensorContract(golden[contract.ComparisonId], contract, "golden", problems);
            RequireTensorContract(candidate[contract.ComparisonId], contract, "candidate", problems);
        }
        if (problems.Count > 0)
        {
            return new ComparisonNoEvidence("comparison_tensor_contract", new ComparisonSequence<string>(problems));
        }
        ToleranceComparisonResult result = resolution switch
        {
            UnresolvedEffectiveBounds unresolved => unresolved.Evidence,
            ResolvedEffectiveBounds resolved => CompareResolved(contracts, golden, candidate, resolved, exactFailures),
            _ => throw new ArgumentException(
                "Effective bounds must be resolved bounds or explicit missing evidence.",
                nameof(resolution)
            ),
        };
        return result;
    }

    private static void RequireResolution(EffectiveBoundsResolution resolution)
    {
        ArgumentNullException.ThrowIfNull(resolution);
        bool hasDeclaredPayload = resolution switch
        {
            ResolvedEffectiveBounds resolved => resolved.Bounds is not null
                && resolved.RouteContributions is not null
                && resolved.ConservativeOverlapReasonIds is not null,
            UnresolvedEffectiveBounds unresolved => unresolved.Evidence is not null,
            _ => false,
        };
        if (!hasDeclaredPayload)
        {
            throw new ArgumentException(
                "Effective bounds must retain a complete declared variant payload.",
                nameof(resolution)
            );
        }
    }

    private static ToleranceComparisonVerdict CompareResolved(
        ComparisonSequence<TensorComparisonContract> contracts,
        IReadOnlyDictionary<string, ComparisonTensor> golden,
        IReadOnlyDictionary<string, ComparisonTensor> candidate,
        ResolvedEffectiveBounds resolved,
        ComparisonSequence<string> exactFailures
    )
    {
        Dictionary<string, double> limits = resolved.Bounds.ToDictionary(
            row => row.ComparisonId,
            row => row.EffectiveAbsoluteFloor,
            StringComparer.Ordinal
        );
        if (contracts.Any(contract => !limits.ContainsKey(contract.ComparisonId)))
        {
            throw new ArgumentException("Resolved bounds must cover every declared comparison role.");
        }
        List<NumericComparisonDiagnostic> diagnostics = [];
        foreach (TensorComparisonContract contract in contracts)
        {
            ComparisonTensor reference = golden[contract.ComparisonId];
            ComparisonTensor observed = candidate[contract.ComparisonId];
            BFloat16ComparisonInput? discrete = CreateDiscreteInput(contract, reference, observed);
            diagnostics.Add(
                NumericComparison.Evaluate(
                    contract.ComparisonId,
                    reference.Values.ToArray(),
                    observed.Values.ToArray(),
                    limits[contract.ComparisonId],
                    contract.RelativeAccumulationLimit,
                    discrete
                )
            );
        }
        return new ToleranceComparisonVerdict(
            new ComparisonSequence<NumericComparisonDiagnostic>(diagnostics),
            exactFailures
        );
    }

    private static IEnumerable<string> Closure(string[] expected, IEnumerable<string> observedIds, string role)
    {
        string[] observed = [.. observedIds];
        return expected
            .Where(id => !observed.Contains(id, StringComparer.Ordinal))
            .Select(id => role + ":missing:" + id)
            .Concat(
                observed.Where(id => !expected.Contains(id, StringComparer.Ordinal)).Select(id => role + ":extra:" + id)
            );
    }

    private static void RequireContracts(ComparisonSequence<TensorComparisonContract> contracts)
    {
        if (
            contracts.Count == 0
            || contracts.Select(row => row.ComparisonId).Distinct(StringComparer.Ordinal).Count() != contracts.Count
        )
        {
            throw new ArgumentException("Comparison contracts must contain a complete nonempty unique role inventory.");
        }
        foreach (TensorComparisonContract contract in contracts)
        {
            RequireContract(contract);
        }
    }

    private static void RequireContract(TensorComparisonContract contract)
    {
        bool isBFloat16 = contract.NumericMode == "bf16";
        bool hasDiscreteGate = contract.BFloat16Gate is not null;
        bool bfloat16GateMatchesMode = isBFloat16 == hasDiscreteGate;
        if (
            string.IsNullOrEmpty(contract.ComparisonId)
            || contract.NumericMode is not ("fp32" or "bf16")
            || contract.Shape.Any(dimension => dimension == 0)
            || !bfloat16GateMatchesMode
        )
        {
            throw new ArgumentException(
                "Comparison role, shape, numeric mode and optional discrete gate must agree exactly."
            );
        }
        DirectedBounds.RequireNonnegative(contract.ConcreteAbsoluteFloor);
        if (contract.RelativeAccumulationLimit is double relative)
        {
            DirectedBounds.RequireNonnegative(relative);
        }
    }

    private static void RequireTensorContract(
        ComparisonTensor tensor,
        TensorComparisonContract contract,
        string role,
        List<string> problems
    )
    {
        ulong count = 1;
        foreach (ulong dimension in contract.Shape)
        {
            count = checked(count * dimension);
        }
        bool bf16 = contract.NumericMode == "bf16";
        if (
            tensor.NumericMode != contract.NumericMode
            || tensor.Shape != contract.Shape
            || tensor.Values.Count == 0
            || (ulong)tensor.Values.Count != count
            || bf16 != (tensor.BFloat16Codes is not null)
            || tensor.BFloat16Codes is not null && tensor.BFloat16Codes.Count != tensor.Values.Count
        )
        {
            problems.Add(role + ":" + contract.ComparisonId + ":dtype_or_shape");
        }
    }

    private static BFloat16ComparisonInput? CreateDiscreteInput(
        TensorComparisonContract contract,
        ComparisonTensor golden,
        ComparisonTensor candidate
    )
    {
        TensorComparisonGate? gate = contract.BFloat16Gate;
        return gate is null
            ? null
            : new BFloat16ComparisonInput(
                golden.BFloat16Codes!,
                candidate.BFloat16Codes!,
                gate.PermittedMismatchCount,
                gate.MaximumNonexemptCodeDistance,
                gate.CancellationExemptFlatIndices
            );
    }
}
