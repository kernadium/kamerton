using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Diagnostics;

/// <summary>
/// Consumes exact retained asset leaves and its full open-route function; does not generate or enlarge any tolerance.
/// </summary>
internal sealed partial class RetainedTolerancePlan
{
    private readonly record struct GraphPlanKey(
        string ContentSha256,
        string Phase,
        string NumericMode,
        string SelectedIds
    );

    private static readonly ConcurrentDictionary<string, byte> CanonicalNumericalDigests = new(StringComparer.Ordinal);
    private static readonly ConcurrentDictionary<GraphPlanKey, Lazy<RetainedTolerancePlan>> GraphPlans = new();
    private static readonly ConcurrentDictionary<string, Lazy<RetainedTolerancePlan>> OptimizerPlans = new(
        StringComparer.Ordinal
    );

    private readonly Dictionary<string, double> concreteFloors;

    private RetainedTolerancePlan(
        Dictionary<string, double> concreteFloors,
        ComparisonSequence<TensorComparisonContract> contracts,
        ComparisonSequence<ElementaryRouteRequirement> requirements,
        ulong? exactUpdateCount
    )
    {
        this.concreteFloors = concreteFloors;
        Contracts = contracts;
        Requirements = requirements;
        ExactUpdateCount = exactUpdateCount;
    }

    internal ComparisonSequence<TensorComparisonContract> Contracts { get; }
    internal ComparisonSequence<ElementaryRouteRequirement> Requirements { get; }
    internal ulong? ExactUpdateCount { get; }

    internal static RetainedTolerancePlan Graph(
        RetainedSelftestArtifact artifact,
        string phase,
        string numericMode,
        ComparisonSequence<string> selectedIds
    )
    {
        RequireToleranceMetadata(artifact);
        byte[] bytes = artifact.CopyBytes();
        string contentSha256 = Convert.ToHexStringLower(SHA256.HashData(bytes));
        GraphPlanKey key = new(
            contentSha256,
            phase,
            numericMode,
            string.Concat(selectedIds.Select(id => $"{id.Length}:{id};"))
        );
        return GetOrCompute(GraphPlans, key, () => ParseGraph(bytes, contentSha256, phase, numericMode, selectedIds));
    }

    private static RetainedTolerancePlan ParseGraph(
        byte[] bytes,
        string contentSha256,
        string phase,
        string numericMode,
        ComparisonSequence<string> selectedIds
    )
    {
        using JsonDocument document = OpenValidatedBytes(bytes, contentSha256, "graph_phase_tolerance_v1");
        JsonElement payload = document.RootElement.GetProperty("payload");
        SnapshotJson.RequireFields(
            payload,
            "asset_version",
            "tolerance_decision_id",
            "phase",
            "numeric_mode",
            "comparisons",
            "generation_route_contributions",
            "route_envelope_requirements"
        );
        RequireDecision(payload, "tol001_graph_phase_asset_v1");
        SelftestComparisonRecords.RequireText(payload.GetProperty("phase"), phase);
        SelftestComparisonRecords.RequireText(payload.GetProperty("numeric_mode"), numericMode);
        Dictionary<string, TensorComparisonContract> rows = [with(StringComparer.Ordinal)];
        foreach (JsonElement row in payload.GetProperty("comparisons").EnumerateArray())
        {
            TensorComparisonContract contract = RetainedToleranceRows.Graph(row);
            if (!rows.TryAdd(contract.ComparisonId, contract))
            {
                throw new JsonException("Retained graph tolerance comparison IDs must be unique.");
            }
        }
        if (
            selectedIds.Count == 0
            || selectedIds.Distinct(StringComparer.Ordinal).Count() != selectedIds.Count
            || selectedIds.Any(id => !rows.ContainsKey(id))
        )
        {
            throw new JsonException("Every declared selftest role must select exactly one retained tolerance row.");
        }
        ComparisonSequence<TensorComparisonContract> selected = new(selectedIds.Select(id => rows[id]));
        Dictionary<string, double> floors = rows.ToDictionary(
            pair => pair.Key,
            pair => pair.Value.ConcreteAbsoluteFloor,
            StringComparer.Ordinal
        );
        ComparisonSequence<ElementaryRouteRequirement> requirements = new(
            payload.GetProperty("route_envelope_requirements").EnumerateArray().Select(RetainedToleranceRows.Route)
        );
        return new RetainedTolerancePlan(floors, selected, requirements, null);
    }

    internal ToleranceComparisonResult Compare(
        IReadOnlyDictionary<string, ComparisonTensor> golden,
        IReadOnlyDictionary<string, ComparisonTensor> candidate,
        ComparisonSequence<ElementaryRouteBinding> bindings,
        ElementaryEnvelopeCatalog catalog,
        ulong? candidateUpdateCount = null
    )
    {
        EffectiveBoundsResolution resolution = ElementaryRouteResolution.Resolve(
            concreteFloors,
            Requirements,
            bindings,
            catalog
        );
        ComparisonSequence<string> exact = new(
            ExactUpdateCount is ulong expected && candidateUpdateCount != expected ? ["exact_update_count"] : []
        );
        return NumericComparisonBatch.Compare(Contracts, golden, candidate, resolution, exact);
    }

    internal static JsonDocument Open(RetainedSelftestArtifact artifact, string kind)
    {
        RequireToleranceMetadata(artifact);
        byte[] bytes = artifact.CopyBytes();
        return OpenValidatedBytes(bytes, Convert.ToHexStringLower(SHA256.HashData(bytes)), kind);
    }

    private static void RequireToleranceMetadata(RetainedSelftestArtifact artifact)
    {
        if (
            artifact.Identity.ContractId != "kamerton:tolerance:1.0"
            || artifact.Identity.MediaType != "application/json"
        )
        {
            throw new JsonException(
                "Retained comparison requires the typed tolerance artifact, not another metadata family."
            );
        }
    }

    private static JsonDocument OpenValidatedBytes(byte[] bytes, string contentSha256, string kind)
    {
        if (!CanonicalNumericalDigests.ContainsKey(contentSha256))
        {
            byte[] canonical = ProtocolJson.CanonicalizeNumericalArtifact(bytes);
            if (!bytes.AsSpan().SequenceEqual(canonical))
            {
                throw new JsonException(
                    "Retained tolerance bytes must use the exact canonical numerical-artifact encoding."
                );
            }
            _ = CanonicalNumericalDigests.TryAdd(contentSha256, 0);
        }

        JsonDocument document = JsonDocument.Parse(bytes);
        try
        {
            SnapshotJson.RequireFields(document.RootElement, "artifact_kind", "contract_id", "payload");
            SelftestComparisonRecords.RequireText(document.RootElement.GetProperty("artifact_kind"), kind);
            SelftestComparisonRecords.RequireText(
                document.RootElement.GetProperty("contract_id"),
                "kamerton:tolerance:1.0"
            );
            return document;
        }
        catch
        {
            document.Dispose();
            throw;
        }
    }

    private static RetainedTolerancePlan GetOrCompute<TKey>(
        ConcurrentDictionary<TKey, Lazy<RetainedTolerancePlan>> cache,
        TKey key,
        Func<RetainedTolerancePlan> factory
    )
        where TKey : notnull
    {
        Lazy<RetainedTolerancePlan> entry = cache.GetOrAdd(key, _ => new(factory));
        try
        {
            return entry.Value;
        }
        catch
        {
            _ = cache.TryRemove(KeyValuePair.Create(key, entry));
            throw;
        }
    }

    private static void RequireDecision(JsonElement payload, string version)
    {
        SelftestComparisonRecords.RequireText(payload.GetProperty("asset_version"), version);
        SelftestComparisonRecords.RequireText(payload.GetProperty("tolerance_decision_id"), "TOL-001");
    }
}
