using System.Linq;
using System.Text.Json;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Diagnostics;

/// <summary>Typed retained row consumption with exact metadata and finite coordinate coverage checks.</summary>
internal static class RetainedToleranceRows
{
    internal static TensorComparisonContract Graph(JsonElement row)
    {
        SnapshotJson.RequireFields(
            row,
            "comparison_id",
            "shape",
            "numeric_mode",
            "local_reduction",
            "store_floor",
            "intrinsic_reduction_floors",
            "dependencies",
            "relative_accumulation_limit",
            "concrete_absolute_floor",
            "per_coordinate_concrete_absolute_floors",
            "bfloat16_discrete_gate",
            "cancellation_exempt_flat_indices",
            "physical_reason_ids"
        );
        string id = SelftestComparisonRecords.Text(row.GetProperty("comparison_id"));
        string mode = SelftestComparisonRecords.Text(row.GetProperty("numeric_mode"));
        if (mode is not ("fp32" or "bf16"))
        {
            throw new JsonException("Retained graph comparison numeric mode must be explicit fp32 or bf16.");
        }
        ComparisonSequence<ulong> shape = ToleranceNumbers.Shape(row.GetProperty("shape"));
        JsonElement store = row.GetProperty("store_floor");
        SelftestComparisonRecords.RequireText(store.GetProperty("store_site"), id);
        SelftestComparisonRecords.RequireText(store.GetProperty("numeric_mode"), mode);
        JsonElement reduction = row.GetProperty("local_reduction");
        SelftestComparisonRecords.RequireText(reduction.GetProperty("site"), id);
        double floor = ToleranceNumbers.Nonnegative(row.GetProperty("concrete_absolute_floor"));
        _ = RequireCoverage(floor, row.GetProperty("per_coordinate_concrete_absolute_floors"), shape);
        _ = RequireCoverage(
            ToleranceNumbers.Nonnegative(store.GetProperty("absolute_quantum_norm")),
            store.GetProperty("per_coordinate_absolute_quantums"),
            shape
        );
        return new TensorComparisonContract(
            id,
            shape,
            mode,
            floor,
            ToleranceNumbers.OptionalNonnegative(row.GetProperty("relative_accumulation_limit")),
            RetainedBFloat16Gate.Read(row, mode, shape)
        );
    }

    internal static ElementaryRouteRequirement Route(JsonElement row)
    {
        SnapshotJson.RequireFields(
            row,
            "requirement_id",
            "route_id",
            "function_family",
            "target_comparison_id",
            "ulp_coefficients",
            "catalog_series_id",
            "physical_reason_id",
            "base_floor_overlap_reason_id"
        );
        JsonElement overlap = row.GetProperty("base_floor_overlap_reason_id");
        ElementaryRouteRequirement requirement = new(
            SelftestComparisonRecords.Text(row.GetProperty("requirement_id")),
            SelftestComparisonRecords.Text(row.GetProperty("route_id")),
            SelftestComparisonRecords.Text(row.GetProperty("function_family")),
            SelftestComparisonRecords.Text(row.GetProperty("target_comparison_id")),
            new ComparisonSequence<ElementaryUlpCoefficient>(
                row.GetProperty("ulp_coefficients").EnumerateArray().Select(Coefficient)
            ),
            SelftestComparisonRecords.Text(row.GetProperty("catalog_series_id")),
            SelftestComparisonRecords.Text(row.GetProperty("physical_reason_id")),
            overlap.ValueKind == JsonValueKind.Null ? null : SelftestComparisonRecords.Text(overlap)
        );
        ElementaryRouteValidation.Requirement(requirement);
        return requirement;
    }

    internal static TensorComparisonContract Optimizer(JsonElement row, string suffix, bool moment)
    {
        SnapshotJson.RequireFields(
            row,
            "comparison_id",
            "concrete_absolute_floor",
            "per_coordinate_absolute_limits",
            "physical_reason_ids",
            "q8_reconstruction",
            "shape"
        );
        string id = SelftestComparisonRecords.Text(row.GetProperty("comparison_id"));
        if (!id.EndsWith(suffix, System.StringComparison.Ordinal) || id == suffix)
        {
            throw new JsonException("Retained optimizer comparison ID must identify its declared role.");
        }
        ComparisonSequence<ulong> shape = ToleranceNumbers.Shape(row.GetProperty("shape"));
        double floor = ToleranceNumbers.Nonnegative(row.GetProperty("concrete_absolute_floor"));
        double[] parent = RequireCoverage(floor, row.GetProperty("per_coordinate_absolute_limits"), shape);
        JsonElement q8 = row.GetProperty("q8_reconstruction");
        bool reconstructed = q8.ValueKind != JsonValueKind.Null;
        string[] reasons = reconstructed
            ?
            [
                "optimizer_dependency_propagation",
                "fp32_optimizer_operation_rounding",
                "q8_data_dependent_reconstruction",
            ]
            : ["optimizer_dependency_propagation", "fp32_optimizer_operation_rounding"];
        if (
            !row.GetProperty("physical_reason_ids")
                .EnumerateArray()
                .Select(SelftestComparisonRecords.Text)
                .SequenceEqual(reasons)
        )
        {
            throw new JsonException(
                "Retained optimizer comparison physical reasons contradict its reconstructed state."
            );
        }
        if (reconstructed)
        {
            RequireReconstruction(q8, parent, shape, floor, suffix, moment);
        }
        return new TensorComparisonContract(id, shape, "fp32", floor, null, null);
    }

    private static void RequireReconstruction(
        JsonElement q8,
        double[] parent,
        ComparisonSequence<ulong> shape,
        double floor,
        string suffix,
        bool moment
    )
    {
        SnapshotJson.RequireFields(
            q8,
            "absolute_limit",
            "blocks",
            "code_distance_is_diagnostic_only",
            "kind",
            "per_coordinate_absolute_limits",
            "physical_reason_id",
            "scale_distance_is_diagnostic_only",
            "shape"
        );
        if (
            !moment
            || !ToleranceNumbers.Shape(q8.GetProperty("shape")).SequenceEqual(shape)
            || q8.GetProperty("code_distance_is_diagnostic_only").ValueKind != JsonValueKind.True
            || q8.GetProperty("scale_distance_is_diagnostic_only").ValueKind != JsonValueKind.True
        )
        {
            throw new JsonException(
                "Retained q8 reconstruction must retain its shape and diagnostic-only stored-code rails."
            );
        }
        SelftestComparisonRecords.RequireText(
            q8.GetProperty("kind"),
            suffix == ".first_moment" ? "signed_first_moment" : "unsigned_second_moment"
        );
        SelftestComparisonRecords.RequireText(q8.GetProperty("physical_reason_id"), "q8_data_dependent_reconstruction");
        SnapshotJson.RequireArray(q8.GetProperty("blocks"));
        double childFloor = ToleranceNumbers.Nonnegative(q8.GetProperty("absolute_limit"));
        double[] child = RequireCoverage(childFloor, q8.GetProperty("per_coordinate_absolute_limits"), shape);
        if (childFloor > floor || child.Where((value, index) => value > parent[index]).Any())
        {
            throw new JsonException("Retained moment comparison must cover its q8 reconstruction child floor.");
        }
    }

    private static ElementaryUlpCoefficient Coefficient(JsonElement row)
    {
        SnapshotJson.RequireFields(
            row,
            "evaluation_dtype",
            "result_quantum_norm",
            "propagation_coefficient",
            "absolute_contribution_per_ulp"
        );
        return new ElementaryUlpCoefficient(
            SelftestComparisonRecords.Text(row.GetProperty("evaluation_dtype")),
            ToleranceNumbers.Nonnegative(row.GetProperty("result_quantum_norm")),
            ToleranceNumbers.Nonnegative(row.GetProperty("propagation_coefficient")),
            ToleranceNumbers.Nonnegative(row.GetProperty("absolute_contribution_per_ulp"))
        );
    }

    private static double[] RequireCoverage(double floor, JsonElement coordinates, ComparisonSequence<ulong> shape)
    {
        double[] values = ToleranceNumbers.Tensor(coordinates, shape);
        return DirectedBounds.Norm2IsCovered(floor, values)
            ? values
            : throw new JsonException("Retained scalar tolerance underbounds its exact coordinate L2 floor.");
    }
}
