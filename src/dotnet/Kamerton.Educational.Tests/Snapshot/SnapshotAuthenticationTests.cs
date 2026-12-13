using System;
using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Tests.ActivationCaches;
using Kamerton.Educational.Tests.Forward;
using Kamerton.SnapshotArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.Snapshot;

/// <summary>
/// One family-level negative matrix for the shared closed cache producer and authenticated byte owner.
/// </summary>
public sealed class SnapshotAuthenticationTests
{
    /// <summary>
    /// Persisted content identifiers use the same established wire spelling as ordinary artifact admission.
    /// </summary>
    [Theory]
    [InlineData("name", "", Label = "empty-name")]
    [InlineData("name", "bad-name", Label = "malformed-name")]
    [InlineData("contract_id", "", Label = "empty-contract")]
    [InlineData("contract_id", "unknown", Label = "malformed-contract")]
    [InlineData("media_type", "", Label = "empty-media")]
    [InlineData("media_type", "application json", Label = "malformed-media")]
    public void ShouldRejectContentWhenWireSpellingIsMalformed(string field, string value)
    {
        // Given: A lawful content projection admitted before a single spelling mutation.
        JsonObject content = new()
        {
            ["name"] = "activation_cache",
            ["contract_id"] = ForwardRequestContract.TensorPackContract,
            ["media_type"] = ForwardRequestContract.TensorPackMediaType,
            ["byte_count"] = "1",
            ["sha256"] = new string('0', 64),
        };
        SnapshotJson.RequireContentIdentity(JsonSerializer.SerializeToElement(content));

        // When: A string still has the JSON type but not the established artifact spelling.
        content[field] = value;

        // Then: It is a malformed format, not a well-formed identity contradiction.
        Assert.Throws<JsonException>(() =>
            SnapshotJson.RequireContentIdentity(JsonSerializer.SerializeToElement(content))
        );
    }

    /// <summary>Every shared cache-report refusal has a valid original producer as its adjacent control.</summary>
    [Theory]
    [InlineData("train-steps", false, Label = "forward-no-train-steps")]
    [InlineData("selftest", true, Label = "forward-null-selftest")]
    [InlineData("update", true, Label = "forward-null-update")]
    [InlineData("source-state", true, Label = "forward-null-state-source")]
    [InlineData("empty-snapshots", false, Label = "exact-one-snapshot-empty")]
    [InlineData("extra-snapshot", false, Label = "exact-one-snapshot-extra")]
    [InlineData("wrong-tuple", false, Label = "wrong-well-formed-producer-tuple")]
    [InlineData("input", false, Label = "snapshot-report-input-join")]
    [InlineData("target", true, Label = "cache-target-must-be-null")]
    [InlineData("payload", false, Label = "snapshot-report-cache-output-join")]
    [InlineData("status", true, Label = "persisted-report-unsuccessful-status")]
    [InlineData("exit", true, Label = "persisted-report-unsuccessful-exit")]
    [InlineData("error", true, Label = "persisted-report-contradictory-error")]
    public async Task ShouldRejectReportWhenSharedCacheAuthorityIsContradictory(string mutation, bool malformed)
    {
        // Given: A real forward report accepted by the shared decoder before exactly one mutation.
        using ForwardOperationTestContext producer = ActivationCacheOperationTests.Create();
        producer.DeclareOutput("activation_cache");
        await ActivationCacheOperationTests.Run(producer);
        byte[] original = File.ReadAllBytes(producer.ReportPath);
        ActivationCacheSnapshot valid = ActivationCacheSnapshot.Read(original);
        Assert.Equal("forward", valid.Report.Verb);
        JsonObject report = JsonNode.Parse(original)!.AsObject();
        Mutate(report, mutation);
        byte[] changed = ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(report));

        // When: Shared authentication sees the closed malformed shape or a well-formed contradictory join.
        Exception? error = Record.Exception(() => ActivationCacheSnapshot.Read(changed));

        // Then: Format failures stay distinct from semantic contradictions; original bytes remain independently valid.
        if (malformed)
        {
            Assert.IsType<JsonException>(error);
        }
        else
        {
            Assert.IsType<ArgumentException>(error);
        }
        Assert.Equal(valid.Snapshot.GetRawText(), ActivationCacheSnapshot.Read(original).Snapshot.GetRawText());
    }

    /// <summary>A staged-copy checksum or length mismatch retains the required I/O/format failure class.</summary>
    [Theory]
    [InlineData(false, Label = "changed-copy-digest")]
    [InlineData(true, Label = "changed-copy-length")]
    public void ShouldRejectStagedCopyWhenItDiffersFromAuthenticatedSource(bool length)
    {
        // Given: One shared owner of native, completely authenticated TensorPack bytes and a matching copy identity.
        using SnapshotArtifactSource source = SnapshotTensorArtifacts.Prepare([
            ForwardOperationTestContext.Floating("output", [], [1.25F]),
        ]);
        ArtifactReference original = new(
            "activation_cache",
            ForwardRequestContract.TensorPackContract,
            ForwardRequestContract.TensorPackMediaType,
            "outputs/cache",
            source.ByteCount.ToString(CultureInfo.InvariantCulture),
            source.Sha256
        );
        Assert.Equal(original, source.BindStagedCopy(original).Artifact);
        ArtifactReference changed = new(
            original.Name,
            original.ContractId,
            original.MediaType,
            original.Path,
            length ? (source.ByteCount + 1).ToString(CultureInfo.InvariantCulture) : original.ByteCount,
            length ? original.Sha256 : new string('0', 64)
        );

        // When: A staged artifact claims different bytes from the retained source.
        InvalidDataException error = Assert.Throws<InvalidDataException>(() => source.BindStagedCopy(changed));

        // Then: The protocol classifies checksum/byte-count mismatch as exit four, and the source remains readable.
        Assert.Equal(4, GraphOperationReport.Classify(error, "cache").ExitCode);
        Assert.True(source.Source.CanRead);
        Assert.Equal(source.Inventory.GetRawText(), source.BindStagedCopy(original).Inventory.GetRawText());
    }

    private static void Mutate(JsonObject report, string mutation)
    {
        JsonNode provenance = report["provenance"]!;
        switch (mutation)
        {
            case "train-steps":
                provenance["train_steps"]!.AsArray().Add(new JsonObject());
                break;
            case "selftest":
                provenance["selftest"] = new JsonObject();
                break;
            case "update":
                provenance["update_evidence"] = new JsonObject();
                break;
            case "source-state":
                provenance["source_state_configuration_sha256"] = new string('0', 64);
                break;
            case "empty-snapshots":
                provenance["snapshots"] = new JsonArray();
                break;
            case "extra-snapshot":
                provenance["snapshots"]!.AsArray().Add(provenance["snapshots"]![0]!.DeepClone());
                break;
            case "status":
                report["status"] = "failed";
                break;
            case "exit":
                report["exit_code"] = 1;
                break;
            case "error":
                report["error"] = JsonSerializer.SerializeToNode(new ProtocolError("failed", "unit mutation"));
                break;
            default:
                MutateSnapshot(provenance["snapshots"]![0]!, mutation);
                break;
        }
    }

    private static void MutateSnapshot(JsonNode snapshot, string mutation)
    {
        switch (mutation)
        {
            case "wrong-tuple":
                snapshot["snapshot_identity"]!["producer_verb"] = "backward";
                break;
            case "input":
                snapshot["input_artifact_identities"]![0]!["sha256"] = new string('0', 64);
                break;
            case "target":
                snapshot["target_artifact_identity"] = snapshot["input_artifact_identities"]![0]!.DeepClone();
                break;
            case "payload":
                snapshot["payload_inventory_identity"]!["artifact"]!["sha256"] = new string('0', 64);
                break;
            default:
                throw new ArgumentException("Unknown shared cache mutation.");
        }
    }
}
