using System;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using ComparisonNoEvidence = Kamerton.Diagnostics.ToleranceComparisonResult.ComparisonNoEvidence;
using ToleranceComparisonVerdict = Kamerton.Diagnostics.ToleranceComparisonResult.ToleranceComparisonVerdict;

namespace Kamerton.Diagnostics;

/// <summary>
/// Installed PROTOCOL tolerance_result_json projection only; no numerical operation, new limit or verdict.
/// </summary>
internal static class ToleranceResultJson
{
    internal static byte[] Serialize(ToleranceComparisonResult result)
    {
        ArgumentNullException.ThrowIfNull(result);
        byte[] json = result switch
        {
            ComparisonNoEvidence unavailable => ProtocolJson.SerializeNumericalArtifact(
                new
                {
                    status = unavailable.Status,
                    reason_id = unavailable.ReasonId,
                    detail_ids = unavailable.DetailIds.ToArray(),
                }
            ),
            ToleranceComparisonVerdict verdict => ProtocolJson.SerializeNumericalArtifact(
                new
                {
                    status = verdict.Status,
                    comparisons = verdict.Comparisons.Select(Project).ToArray(),
                    exact_failure_reason_ids = verdict.ExactFailureReasonIds.ToArray(),
                }
            ),
            _ => throw new ArgumentException(
                "Comparison result must be a verdict or explicit missing evidence.",
                nameof(result)
            ),
        };
        return json;
    }

    private static object Project(NumericComparisonDiagnostic row)
    {
        if (
            row.FirstViolatingFlatIndex < 0
            || row.BFloat16?.MismatchCount < 0
            || row.BFloat16?.MaximumNonexemptCodeDistance < 0
            || row.BFloat16?.PermittedMismatchCount > 9_007_199_254_740_991
            || row.MaxAbsLimit < 0
        )
        {
            throw new JsonException(
                "Tolerance result counts and limits must be nonnegative canonical interoperable JSON numbers."
            );
        }
        // JsonSerializer rejects nonfinite members; optional null and all tuple orders remain unchanged.
        return new
        {
            comparison_id = row.ComparisonId,
            passed = row.Passed,
            reference_norm = row.Norms.ReferenceNorm,
            error_norm = row.Norms.ErrorNorm,
            absolute_limit = row.Norms.AbsoluteLimit,
            relative_limit = row.Norms.RelativeLimit,
            effective_limit = row.Norms.EffectiveLimit,
            maximum_absolute_error = row.Norms.MaximumAbsoluteError,
            maximum_finite_relative_error = row.Norms.MaximumFiniteRelativeError,
            first_violating_flat_index = row.FirstViolatingFlatIndex,
            bf16_mismatch_count = row.BFloat16?.MismatchCount,
            bf16_permitted_mismatch_count = row.BFloat16?.PermittedMismatchCount,
            maximum_nonexempt_bf16_code_distance = row.BFloat16?.MaximumNonexemptCodeDistance,
            failure_reason_ids = row.FailureReasonIds.ToArray(),
            max_abs_limit = row.MaxAbsLimit,
            elementwise_violation = ProjectElementwiseViolation(row.ElementwiseViolation),
        };
    }

    private static object? ProjectElementwiseViolation(ElementwiseViolation? violation)
    {
        if (violation is null)
        {
            return null;
        }
        if (
            violation.FlatIndex < 0
            || violation.ElementIndex.Any(axis => axis < 0)
            || violation.AbsoluteError < 0
            || violation.Limit < 0
        )
        {
            throw new JsonException(
                "Elementwise violation indices and limits must be nonnegative canonical JSON numbers."
            );
        }
        return new
        {
            flat_index = violation.FlatIndex,
            element_index = violation.ElementIndex.ToArray(),
            expected = violation.Expected,
            actual = violation.Actual,
            absolute_error = violation.AbsoluteError,
            limit = violation.Limit,
        };
    }
}
