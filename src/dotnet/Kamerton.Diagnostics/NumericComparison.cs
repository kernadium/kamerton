using System;
using System.Collections.Generic;
using System.Linq;

namespace Kamerton.Diagnostics;

/// <summary>
/// The selected finite normwise predicate and independent bf16 rails, evaluated once per family role.
/// </summary>
internal static class NumericComparison
{
    internal static NumericComparisonDiagnostic Evaluate(
        string comparisonId,
        ReadOnlySpan<double> golden,
        ReadOnlySpan<double> candidate,
        double absoluteLimit,
        double? relativeAccumulationLimit,
        BFloat16ComparisonInput? bfloat16 = null
    )
    {
        if (string.IsNullOrEmpty(comparisonId) || golden.IsEmpty || golden.Length != candidate.Length)
        {
            throw new ArgumentException("Comparison requires an identified, complete same-size nonempty tensor pair.");
        }
        DirectedBounds.RequireNonnegative(absoluteLimit);
        double referenceNorm = DirectedBounds.Norm2(golden);
        double? relativeLimit = relativeAccumulationLimit is double relative
            ? DirectedBounds.Product(relative, referenceNorm)
            : null;
        double effectiveLimit = relativeLimit is double resolved ? Math.Max(absoluteLimit, resolved) : absoluteLimit;
        NormwiseObservation observed = ObserveNormwise(golden, candidate, effectiveLimit);
        DiscreteObservation? discrete = bfloat16 is null ? null : ObserveDiscrete(bfloat16, golden.Length);
        ComparisonSequence<string> failures = FailureReasons(observed, discrete);
        ComparisonNorms norms = new(
            referenceNorm,
            observed.ErrorNorm,
            absoluteLimit,
            relativeLimit,
            effectiveLimit,
            observed.MaximumAbsoluteError,
            observed.MaximumFiniteRelativeError
        );
        return new NumericComparisonDiagnostic(
            comparisonId,
            failures.Count == 0,
            norms,
            FirstViolation(observed, discrete),
            discrete?.Counts,
            failures
        );
    }

    private static ComparisonSequence<string> FailureReasons(
        NormwiseObservation observed,
        DiscreteObservation? discrete
    )
    {
        List<string> failures = [];
        if (observed.NonfiniteIndex is not null)
        {
            failures.Add("nonfinite_candidate");
        }
        else if (!observed.Passed)
        {
            failures.Add("normwise_limit");
        }
        if (discrete is not null)
        {
            if ((ulong)discrete.Counts.MismatchCount > discrete.Counts.PermittedMismatchCount)
            {
                failures.Add("bf16_mismatch_count");
            }
            if (discrete.FirstRailIndex is not null)
            {
                failures.Add("bf16_non_exempt_code_distance");
            }
        }
        return new ComparisonSequence<string>(failures);
    }

    private static int? FirstViolation(NormwiseObservation observed, DiscreteObservation? discrete)
    {
        return observed.NonfiniteIndex
            ?? discrete?.FirstRailIndex
            ?? (
                !observed.Passed ? observed.MaximumErrorIndex
                : discrete is not null && (ulong)discrete.Counts.MismatchCount > discrete.Counts.PermittedMismatchCount
                    ? discrete.FirstMismatchIndex
                : null
            );
    }

    private static NormwiseObservation ObserveNormwise(
        ReadOnlySpan<double> golden,
        ReadOnlySpan<double> candidate,
        double limit
    )
    {
        double[] absoluteError = new double[golden.Length];
        double maximumError = 0;
        double maximumRelative = 0;
        int maximumIndex = 0;
        for (int index = 0; index < candidate.Length; index++)
        {
            if (!double.IsFinite(candidate[index]))
            {
                return new NormwiseObservation(
                    false,
                    double.PositiveInfinity,
                    double.PositiveInfinity,
                    double.PositiveInfinity,
                    index,
                    0
                );
            }
            double error = Math.Abs(candidate[index] - golden[index]);
            absoluteError[index] = error;
            if (error > maximumError)
            {
                maximumError = error;
                maximumIndex = index;
            }
            double ratio = error / Math.Abs(golden[index]);
            if (golden[index] != 0 && double.IsFinite(ratio))
            {
                maximumRelative = Math.Max(maximumRelative, ratio);
            }
        }
        return new NormwiseObservation(
            DirectedBounds.Norm2IsCovered(limit, absoluteError),
            DirectedBounds.Norm2(absoluteError),
            maximumError,
            maximumRelative,
            null,
            maximumIndex
        );
    }

    private static DiscreteObservation ObserveDiscrete(BFloat16ComparisonInput input, int elementCount)
    {
        RequireDiscreteInputs(input, elementCount);
        HashSet<int> exempt = [.. input.CancellationExemptFlatIndices];
        int count = 0;
        int distanceMaximum = 0;
        int? firstRail = null;
        int? firstMismatch = null;
        for (int index = 0; index < elementCount; index++)
        {
            if (input.GoldenCodes[index] != input.CandidateCodes[index])
            {
                count++;
                firstMismatch ??= index;
            }
            if (!exempt.Contains(index))
            {
                int distance = Math.Abs(
                    OrderedCode(input.GoldenCodes[index]) - OrderedCode(input.CandidateCodes[index])
                );
                distanceMaximum = Math.Max(distanceMaximum, distance);
                if (distance > input.MaximumNonexemptCodeDistance)
                {
                    firstRail ??= index;
                }
            }
        }
        return new DiscreteObservation(
            new BFloat16ComparisonCounts(count, input.PermittedMismatchCount, distanceMaximum),
            firstRail,
            firstMismatch
        );
    }

    private static void RequireDiscreteInputs(BFloat16ComparisonInput input, int elementCount)
    {
        if (
            input.GoldenCodes.Count != elementCount
            || input.CandidateCodes.Count != elementCount
            || input.MaximumNonexemptCodeDistance < 0
            || input.PermittedMismatchCount > (ulong)elementCount
            || input.CancellationExemptFlatIndices.Any(index => index < 0 || index >= elementCount)
            || !input.CancellationExemptFlatIndices.SequenceEqual(
                input.CancellationExemptFlatIndices.Distinct().Order()
            )
        )
        {
            throw new ArgumentException(
                "Bf16 comparison requires its complete code tensors and exact sorted discrete gate inputs."
            );
        }
    }

    private static int OrderedCode(ushort value)
    {
        int magnitude = value & 0x7fff;
        return (value & 0x8000) != 0 ? 0x8000 - magnitude : 0x8000 + magnitude;
    }

    private sealed record NormwiseObservation(
        bool Passed,
        double ErrorNorm,
        double MaximumAbsoluteError,
        double MaximumFiniteRelativeError,
        int? NonfiniteIndex,
        int MaximumErrorIndex
    );

    private sealed record DiscreteObservation(
        BFloat16ComparisonCounts Counts,
        int? FirstRailIndex,
        int? FirstMismatchIndex
    );
}
