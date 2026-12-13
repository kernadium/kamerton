using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.TensorPack;

namespace Kamerton.SnapshotArtifacts;

/// <summary>
/// Closed immutable cache/report joins shared by family adapters; no graph configuration or native cache authority.
/// </summary>
internal sealed class ActivationCacheSnapshot
{
    private ActivationCacheSnapshot(EngineReport report, JsonElement snapshot, ArtifactReference input)
    {
        Report = report;
        Snapshot = snapshot;
        Input = input;
    }

    internal EngineReport Report { get; }
    internal JsonElement Snapshot { get; }
    internal ArtifactReference Input { get; }

    internal void RequireConsumerIdentity(
        JsonElement actualProducer,
        ExecutionConfiguration requested,
        ExecutionConfiguration resolved,
        SnapshotVersions versions
    )
    {
        SnapshotJson.RequireProducerIdentity(Snapshot.GetProperty("producer_identity"), actualProducer);
        SnapshotJson.RequireEqual(
            Snapshot.GetProperty("execution_identities"),
            JsonSerializer.SerializeToElement(new { requested_execution = requested, resolved_execution = resolved }),
            "cache consumer execution"
        );
        versions.RequireCompatible(Snapshot);
    }

    internal static ActivationCacheSnapshot Read(byte[] authenticatedReport)
    {
        EngineReport report = AuthenticatedProducerReport.Read(authenticatedReport);
        if (report.Verb != "forward")
        {
            throw new ArgumentException("Activation-cache evidence requires its original successful forward report.");
        }

        SnapshotJson.RequireEqual(
            report.Provenance.GetProperty("train_steps"),
            JsonSerializer.SerializeToElement(Array.Empty<object>()),
            "forward train_steps"
        );
        foreach (string name in new[] { "selftest", "update_evidence", "source_state_configuration_sha256" })
        {
            SnapshotJson.RequireEqual(
                report.Provenance.GetProperty(name),
                JsonSerializer.SerializeToElement<object?>(null),
                name
            );
        }

        JsonElement snapshots = report.Provenance.GetProperty("snapshots");
        SnapshotJson.RequireArray(snapshots);
        if (snapshots.GetArrayLength() != 1)
        {
            throw new ArgumentException("Forward producer must bind exactly one activation-cache snapshot.");
        }

        JsonElement snapshot = snapshots[0];
        SnapshotJson.RequireSnapshotShape(snapshot);
        SnapshotJson.RequireEqual(
            snapshot.GetProperty("snapshot_identity"),
            JsonSerializer.SerializeToElement(
                new
                {
                    producer_verb = "forward",
                    phase = "forward",
                    type = "activation_cache_v1",
                    payload_artifact_name = "activation_cache",
                }
            ),
            "original cache producer"
        );
        SnapshotJson.RequireEqual(
            snapshot.GetProperty("execution_identities"),
            JsonSerializer.SerializeToElement(
                new { requested_execution = report.RequestedExecution, resolved_execution = report.ResolvedExecution }
            ),
            "producer report execution"
        );
        ArtifactReference input = Single(report.Inputs, "input");
        SnapshotJson.RequireEqual(
            snapshot.GetProperty("input_artifact_identities"),
            JsonSerializer.SerializeToElement(new[] { Content(input) }),
            "original input"
        );
        SnapshotJson.RequireEqual(
            snapshot.GetProperty("target_artifact_identity"),
            JsonSerializer.SerializeToElement<object?>(null),
            "cache target"
        );
        SnapshotJson.RequireEqual(
            snapshot.GetProperty("payload_inventory_identity").GetProperty("artifact"),
            Content(Single(report.Outputs, "activation_cache")),
            "producer cache output"
        );
        return new ActivationCacheSnapshot(report, snapshot, input);
    }

    /// <summary>
    /// Takes an engine path-admitted stream and authenticates its immutable cache inventory; no configuration authority
    /// is created.
    /// </summary>
    internal SnapshotArtifactSource Authenticate(
        Stream pathAdmittedSource,
        ArtifactReference artifact,
        TensorPackResourceBudget? budget = null
    )
    {
        SnapshotArtifactSource? authenticated = null;
        try
        {
            SnapshotJson.RequireEqual(
                Content(artifact),
                Content(Single(Report.Outputs, "activation_cache")),
                "supplied cache output"
            );
            JsonElement inventory = Snapshot.GetProperty("payload_inventory_identity");
            ulong count = ulong.Parse(artifact.ByteCount, CultureInfo.InvariantCulture);
            TensorPackResourceBudget limits = budget
                ?? new(count, checked((uint)inventory.GetProperty("records").GetArrayLength()), count);
            authenticated = SnapshotArtifactSource.Authenticate(pathAdmittedSource, count, artifact.Sha256, limits);
            SnapshotJson.RequireEqual(
                inventory.GetProperty("records"),
                authenticated.Inventory,
                "retained cache inventory"
            );
            SnapshotJson.RequireEqual(
                inventory.GetProperty("records_sha256"),
                JsonSerializer.SerializeToElement(
                    ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(authenticated.Inventory))
                ),
                "retained inventory digest"
            );
            return authenticated;
        }
        catch
        {
            authenticated?.Dispose();
            pathAdmittedSource.Dispose();
            throw;
        }
    }

    private static ArtifactReference Single(IReadOnlyList<ArtifactReference> artifacts, string name)
    {
        ArtifactReference[] values = [.. artifacts.Where(artifact => artifact.Name == name)];
        return values.Length == 1
            ? values[0]
            : throw new ArgumentException("Producer requires exactly one " + name + ".");
    }

    private static JsonElement Content(ArtifactReference artifact)
    {
        return SnapshotArtifactIdentity.Content(artifact);
    }
}
