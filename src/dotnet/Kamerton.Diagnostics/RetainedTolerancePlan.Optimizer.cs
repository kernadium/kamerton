using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Diagnostics;

internal sealed partial class RetainedTolerancePlan
{
    /// <summary>
    /// Consumes all retained reconstructed FP32 optimizer roles, never raw-q8 distance vetoes or generated bounds.
    /// </summary>
    internal static RetainedTolerancePlan Optimizer(RetainedSelftestArtifact artifact)
    {
        RequireToleranceMetadata(artifact);
        byte[] bytes = artifact.CopyBytes();
        string contentSha256 = Convert.ToHexStringLower(SHA256.HashData(bytes));
        return GetOrCompute(OptimizerPlans, contentSha256, () => ParseOptimizer(bytes, contentSha256));
    }

    private static RetainedTolerancePlan ParseOptimizer(byte[] bytes, string contentSha256)
    {
        using JsonDocument document = OpenValidatedBytes(bytes, contentSha256, "optimizer_apply_tolerance_v1");
        JsonElement payload = document.RootElement.GetProperty("payload");
        SnapshotJson.RequireFields(
            payload,
            "asset_version",
            "exact_update_count",
            "first_beta_product",
            "first_moments",
            "master_parameters",
            "route_envelope_requirements",
            "second_beta_product",
            "second_moments",
            "tolerance_decision_id"
        );
        RequireDecision(payload, "tol001_optimizer_apply_asset_v1");
        TensorComparisonContract[] masterParameters = Group(payload, "master_parameters", ".master_parameter", false);
        TensorComparisonContract[] firstMoments = Group(payload, "first_moments", ".first_moment", true);
        TensorComparisonContract[] secondMoments = Group(payload, "second_moments", ".second_moment", true);
        RequireAlignment(masterParameters, firstMoments, ".first_moment");
        RequireAlignment(masterParameters, secondMoments, ".second_moment");
        TensorComparisonContract firstBetaProduct = Product(payload, "first_beta_product");
        TensorComparisonContract secondBetaProduct = Product(payload, "second_beta_product");
        ComparisonSequence<TensorComparisonContract> rows = new(
            masterParameters.Concat(firstMoments).Concat(secondMoments).Concat([firstBetaProduct, secondBetaProduct])
        );
        if (rows.Select(row => row.ComparisonId).Distinct(StringComparer.Ordinal).Count() != rows.Count)
        {
            throw new JsonException("Retained optimizer comparison roles must be globally unique.");
        }
        Dictionary<string, double> floors = rows.ToDictionary(
            row => row.ComparisonId,
            row => row.ConcreteAbsoluteFloor,
            StringComparer.Ordinal
        );
        ComparisonSequence<ElementaryRouteRequirement> requirements = new(
            payload.GetProperty("route_envelope_requirements").EnumerateArray().Select(RetainedToleranceRows.Route)
        );
        return new RetainedTolerancePlan(
            floors,
            rows,
            requirements,
            ToleranceNumbers.Count(payload.GetProperty("exact_update_count"))
        );
    }

    private static TensorComparisonContract[] Group(JsonElement payload, string name, string suffix, bool moment)
    {
        TensorComparisonContract[] rows =
        [
            .. payload
                .GetProperty(name)
                .EnumerateArray()
                .Select(row => RetainedToleranceRows.Optimizer(row, suffix, moment)),
        ];
        return rows.Length > 0
            ? rows
            : throw new JsonException("Retained optimizer parameter groups must be nonempty.");
    }

    private static TensorComparisonContract Product(JsonElement payload, string name)
    {
        TensorComparisonContract product = RetainedToleranceRows.Optimizer(
            payload.GetProperty(name),
            "." + name,
            false
        );
        return product.ComparisonId == "optimizer_state." + name
            ? product
            : throw new JsonException("Retained optimizer beta product must identify its exact cohort role.");
    }

    private static void RequireAlignment(
        TensorComparisonContract[] masterParameters,
        TensorComparisonContract[] moments,
        string suffix
    )
    {
        if (
            masterParameters.Length != moments.Length
            || masterParameters
                .Where(
                    (master, index) =>
                        master.ComparisonId[..^".master_parameter".Length] + suffix != moments[index].ComparisonId
                        || !master.Shape.SequenceEqual(moments[index].Shape)
                )
                .Any()
        )
        {
            throw new JsonException(
                "Retained master and moment comparison groups must preserve their full aligned parameter inventory."
            );
        }
    }
}
