using System.Text.Json;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Diagnostics.Selftest;

/// <content>
/// The results inside a published numerical row: each closed outcome or installed missing-evidence reason, and the
/// comparison members behind it.
/// </content>
internal static partial class SelftestReportBinding
{
    private static string ValidatePublishedResult(JsonElement result)
    {
        string status = SelftestComparisonRecords.Text(result.GetProperty("status"));
        if (status == "no_evidence")
        {
            SnapshotJson.RequireFields(result, "status", "reason_id", "detail_ids");
            string reason = SelftestComparisonRecords.Identifier(result.GetProperty("reason_id"));
            if (
                reason
                is not (
                    "unresolved_elementary_function_envelope"
                    or "comparison_role_closure"
                    or "comparison_tensor_contract"
                )
            )
            {
                throw new JsonException("Missing selftest evidence requires an installed reason identity.");
            }
            RequireTextArray(result.GetProperty("detail_ids"));
            return status;
        }
        SnapshotJson.RequireFields(result, "status", "comparisons", "exact_failure_reason_ids");
        if (status is not ("pass" or "fail"))
        {
            throw new JsonException("Selftest numerical evidence must retain a closed outcome.");
        }
        JsonElement comparisons = result.GetProperty("comparisons");
        SnapshotJson.RequireArray(comparisons);
        JsonElement failures = result.GetProperty("exact_failure_reason_ids");
        RequireTextArray(failures);
        bool passed = comparisons.GetArrayLength() > 0 && failures.GetArrayLength() == 0;
        foreach (JsonElement comparison in comparisons.EnumerateArray())
        {
            SnapshotJson.RequireFields(
                comparison,
                "comparison_id",
                "passed",
                "reference_norm",
                "error_norm",
                "absolute_limit",
                "relative_limit",
                "effective_limit",
                "maximum_absolute_error",
                "maximum_finite_relative_error",
                "first_violating_flat_index",
                "bf16_mismatch_count",
                "bf16_permitted_mismatch_count",
                "maximum_nonexempt_bf16_code_distance",
                "failure_reason_ids",
                "max_abs_limit",
                "elementwise_violation"
            );
            _ = SelftestComparisonRecords.Identifier(comparison.GetProperty("comparison_id"));
            RequireTextArray(comparison.GetProperty("failure_reason_ids"));
            passed &= comparison.GetProperty("passed").GetBoolean();
            RequireNumericMembers(comparison);
            RequireElementwiseViolation(comparison.GetProperty("elementwise_violation"));
        }
        SelftestComparisonRecords.RequireText(result.GetProperty("status"), passed ? "pass" : "fail");
        return status;
    }

    private static void RequireTextArray(JsonElement array)
    {
        SnapshotJson.RequireArray(array);
        foreach (JsonElement text in array.EnumerateArray())
        {
            _ = SelftestComparisonRecords.Text(text);
        }
    }

    private static void RequireNumericMembers(JsonElement comparison)
    {
        foreach (JsonProperty field in comparison.EnumerateObject())
        {
            if (field.Name is "comparison_id" or "passed" or "failure_reason_ids" or "elementwise_violation")
            {
                continue;
            }
            bool optional =
                field.Name
                is "relative_limit"
                    or "max_abs_limit"
                    or "first_violating_flat_index"
                    or "bf16_mismatch_count"
                    or "bf16_permitted_mismatch_count"
                    or "maximum_nonexempt_bf16_code_distance";
            if (optional && field.Value.ValueKind == JsonValueKind.Null)
            {
                continue;
            }
            double number = field.Value.GetDouble();
            if (!double.IsFinite(number) || number < 0)
            {
                throw new JsonException("Numerical selftest diagnostics require nonnegative finite members.");
            }
            if (
                field.Name
                is "first_violating_flat_index"
                    or "bf16_mismatch_count"
                    or "bf16_permitted_mismatch_count"
                    or "maximum_nonexempt_bf16_code_distance"
            )
            {
                if (!field.Value.TryGetUInt64(out ulong count) || count > 9_007_199_254_740_991)
                {
                    throw new JsonException("Selftest counts require interoperable nonnegative JSON integers.");
                }
            }
        }
    }

    private static void RequireElementwiseViolation(JsonElement violation)
    {
        if (violation.ValueKind == JsonValueKind.Null)
        {
            return;
        }
        SnapshotJson.RequireFields(
            violation,
            "flat_index",
            "element_index",
            "expected",
            "actual",
            "absolute_error",
            "limit"
        );
        RequireSafeIndex(violation.GetProperty("flat_index"));
        JsonElement coordinates = violation.GetProperty("element_index");
        SnapshotJson.RequireArray(coordinates);
        foreach (JsonElement axis in coordinates.EnumerateArray())
        {
            RequireSafeIndex(axis);
        }
        RequireFinite(violation.GetProperty("expected"), nonnegative: false);
        RequireFinite(violation.GetProperty("actual"), nonnegative: false);
        RequireFinite(violation.GetProperty("absolute_error"), nonnegative: true);
        RequireFinite(violation.GetProperty("limit"), nonnegative: true);
    }

    private static void RequireSafeIndex(JsonElement value)
    {
        if (!value.TryGetUInt64(out ulong index) || index > 9_007_199_254_740_991)
        {
            throw new JsonException("Elementwise violation indices require interoperable nonnegative JSON integers.");
        }
    }

    private static void RequireFinite(JsonElement value, bool nonnegative)
    {
        double number = value.GetDouble();
        if (!double.IsFinite(number) || (nonnegative && number < 0))
        {
            throw new JsonException("Elementwise violation values require finite JSON numbers.");
        }
    }
}
