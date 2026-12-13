using System;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Diagnostics.Selftest;

/// <summary>Shared retained-reference binding; never selects or executes an engine route.</summary>
internal static class SelftestComparisonBindings
{
    internal static SelftestNumericalExecutionResult CaptureGraph(
        RetainedSelftestCase fixture,
        SnapshotArtifactSource forward,
        SnapshotArtifactSource backward,
        ComparisonSequence<ToleranceComparisonResult> results
    )
    {
        RetainedSelftestArtifact expectedForward = fixture.ReadTensorPack("phase01_expected_forward");
        RetainedSelftestArtifact expectedBackward = fixture.ReadTensorPack("phase01_expected_backward");
        return new(
            results,
            new([
                SelftestContentIdentity.Retained(expectedForward),
                SelftestContentIdentity.Retained(expectedBackward),
            ]),
            new([
                SelftestContentIdentity.Observed(expectedForward.Identity.Name, forward),
                SelftestContentIdentity.Observed(expectedBackward.Identity.Name, backward),
            ])
        );
    }

    internal static (SelftestContentIdentity[] Expected, SelftestContentIdentity[] Observed) CaptureOptimizer(
        RetainedSelftestCase fixture,
        uint index,
        OptimizerSelftestObservation observed
    )
    {
        RetainedOptimizerSelftestState expected = RetainedOptimizerSelftestState.ReadGolden(fixture, index);
        return (
            [SelftestContentIdentity.Retained(expected.Parameters), SelftestContentIdentity.Retained(expected.State)],
            [
                SelftestContentIdentity.Observed(expected.Parameters.Identity.Name, observed.Parameters),
                SelftestContentIdentity.Observed(expected.State.Identity.Name, observed.StoredOptimizerState),
            ]
        );
    }

    internal static void BindGraph(JsonElement comparison, RetainedSelftestCase fixture)
    {
        foreach (bool forward in new[] { true, false })
        {
            string phase = forward ? "canonical_forward_v1" : "canonical_backward_v1";
            JsonElement[] entries =
            [
                .. comparison
                    .GetProperty("comparisons")
                    .EnumerateArray()
                    .Where(entry => entry.GetProperty("phase").GetString() == phase),
            ];
            string[] ids = [.. entries.Select(entry => entry.GetProperty("comparison_id").GetString()!)];
            if (!ids.SequenceEqual(RetainedGraphComparison.Sites(fixture, forward)))
            {
                throw new JsonException(
                    "Graph execution must cover the exact ordered retained phase comparison sites."
                );
            }
            RetainedSelftestArtifact expected = fixture.ReadTensorPack(
                forward ? "phase01_expected_forward" : "phase01_expected_backward"
            );
            RetainedSelftestArtifact tolerance = fixture.ReadArtifact(
                forward ? "phase01_forward_tolerance" : "phase01_backward_tolerance",
                "kamerton:tolerance:1.0",
                "application/json"
            );
            foreach (JsonElement entry in entries)
            {
                BindIdentity(entry.GetProperty("expected_pack_identity"), expected);
                BindIdentity(entry.GetProperty("tolerance_asset_identity"), tolerance);
            }
        }
    }

    internal static void BindOptimizer(JsonElement step, RetainedSelftestCase fixture, uint index)
    {
        string prefix = "apply" + index.ToString("D2", CultureInfo.InvariantCulture);
        RetainedSelftestArtifact tolerance = fixture.ReadArtifact(
            prefix + "_optimizer_tolerance",
            "kamerton:tolerance:1.0",
            "application/json"
        );
        RetainedTolerancePlan plan = RetainedTolerancePlan.Optimizer(tolerance);
        string[] identifiers =
        [
            .. step.GetProperty("groups")
                .EnumerateArray()
                .SelectMany(group => group.GetProperty("comparisons").EnumerateArray())
                .Select(entry => SelftestComparisonRecords.Text(entry.GetProperty("comparison_id"))),
        ];
        if (
            !identifiers.SequenceEqual(plan.Contracts.Select(contract => contract.ComparisonId))
            || ToleranceNumbers.Count(step.GetProperty("exact_update_count")) != plan.ExactUpdateCount
        )
        {
            throw new JsonException(
                "Optimizer execution must retain every declared group/site in retained asset order and its exact update count."
            );
        }
        RetainedOptimizerSelftestState state = RetainedOptimizerSelftestState.ReadGolden(fixture, index);
        JsonElement expected = step.GetProperty("expected_state");
        BindIdentity(expected.GetProperty("parameters"), state.Parameters);
        BindIdentity(expected.GetProperty("optimizer_state"), state.Descriptor);
        BindIdentity(expected.GetProperty("optimizer_state_tensorpack"), state.State);
        BindIdentity(expected.GetProperty("neuron_reset_ledger"), state.Ledger);
        foreach (JsonElement group in step.GetProperty("groups").EnumerateArray())
        {
            foreach (JsonElement entry in group.GetProperty("comparisons").EnumerateArray())
            {
                BindIdentity(entry.GetProperty("tolerance_asset_identity"), tolerance);
                BindIdentity(
                    entry.GetProperty("expected_pack_identity"),
                    group.GetProperty("group").GetString() == "master_parameters" ? state.Parameters : state.State
                );
            }
        }
    }

    private static void BindIdentity(JsonElement declared, RetainedSelftestArtifact actual)
    {
        if (
            declared.GetProperty("sha256").GetString() != actual.Identity.Sha256
            || declared.GetProperty("byte_count").GetString() != actual.Identity.ByteCount
            || declared.GetProperty("contract_id").GetString() != actual.Identity.ContractId
            || (
                declared.TryGetProperty("media_type", out JsonElement media)
                && media.GetString() != actual.Identity.MediaType
            )
        )
        {
            throw new JsonException("Selftest execution reference differs from its declared comparison identity.");
        }
    }

    internal static JsonElement ReadInput(string digest, ExecutionConfiguration route, Func<string, byte[]> read)
    {
        byte[] bytes = read(digest);
        if (!bytes.AsSpan().SequenceEqual(ProtocolJson.Canonicalize(bytes)))
        {
            throw new JsonException("Numerical selftest input must retain canonical wrapper bytes.");
        }
        using JsonDocument document = JsonDocument.Parse(bytes);
        JsonElement wrapper = document.RootElement;
        SnapshotJson.RequireFields(wrapper, "contract_id", "fixture_id", "numeric_mode", "source_case_manifests");
        SelftestComparisonRecords.RequireText(wrapper.GetProperty("contract_id"), ProtocolConstants.ContractId);
        SelftestComparisonRecords.RequireText(wrapper.GetProperty("numeric_mode"), route.ComputeDtype);
        return wrapper.Clone();
    }

    internal static RetainedSelftestCase ReadCase(JsonElement identity, Func<string, byte[]> read)
    {
        SelftestComparisonRecords.Artifact(identity, read);
        SelftestComparisonRecords.RequireText(identity.GetProperty("contract_id"), "kamerton:case_manifest:1.0");
        string digest = identity.GetProperty("sha256").GetString()!;
        byte[] bytes = read(digest);
        return RetainedSelftestCase.Authenticate(bytes, (ulong)bytes.LongLength, digest, read);
    }
}
