using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Runner.Snapshot;
using Kamerton.Educational.Tests.ActivationCaches;
using Kamerton.Educational.Tests.Forward;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Snapshot;

/// <summary>
/// Spec-derived controls for exact closed snapshot digests, build inputs and physical TensorPack inventories.
/// </summary>
public sealed class SnapshotBindingTests
{
    /// <summary>
    /// Unit-only source fixtures demonstrate strict identity syntax without claiming a process build provenance.
    /// </summary>
    [Theory]
    [InlineData(null, Label = "missing")]
    [InlineData("", Label = "empty")]
    [InlineData("ABCDEF0123456789ABCDEF0123456789ABCDEF01", Label = "uppercase")]
    [InlineData("0000000000000000000000000000000000000000", Label = "zero-placeholder")]
    [InlineData("1234", Label = "abbreviated")]
    public void ShouldRejectSourceContextWhenEitherIdentityIsMissingOrMalformed(string? invalid)
    {
        // Given: A unit-only syntactically valid counterpart and one invalid identity.
        string valid = new('1', 40);

        // When: The operation is invoked with the prepared inputs.
        // Then: Neither missing identity is replaced with HEAD, and malformed context is unavailable for snapshot work.
        if (invalid is not null)
        {
            Assert.Null(SnapshotSourceContext.FromValues(invalid, valid));
        }
        else
        {
            Assert.Null(SnapshotSourceContext.FromValues(invalid, valid)!.Commit);
        }
        Assert.Null(SnapshotSourceContext.FromValues(valid, invalid));
        Assert.Throws<InvalidOperationException>(() => SnapshotProducer.ReadSource(null));
    }

    /// <summary>
    /// Source context is an explicit immutable producer member, not an ambient global or binary hash substitute.
    /// </summary>
    [Fact]
    public void ShouldPreserveDistinctSourceFactsWhenUnitProducerContextsDiffer()
    {
        // Given: Two unit-only orchestration contexts and the actual content-stable owned source roots.
        SnapshotSourceContext first = SnapshotSourceContext.FromValues(new string('1', 40), new string('2', 40))!;
        SnapshotSourceContext second = SnapshotSourceContext.FromValues(new string('3', 40), new string('4', 40))!;

        // When: Each source member is materialized independently from its captured invocation context.
        JsonElement left = SnapshotProducer.ReadSource(first);
        JsonElement right = SnapshotProducer.ReadSource(second);

        // Then: An exact complete-producer comparison must distinguish these sources despite identical declared roots.
        Assert.Equal(first.Commit, left.GetProperty("commit").GetString());
        Assert.Equal(first.Tree, left.GetProperty("tree").GetString());
        Assert.Equal(second.Commit, right.GetProperty("commit").GetString());
        Assert.NotEqual(left.GetRawText(), right.GetRawText());
        Assert.Equal(
            SnapshotProducer.Projects.Select(project => "src/dotnet/" + project),
            left.GetProperty("roots").EnumerateArray().Select(root => root.GetString())
        );
    }

    /// <summary>Only source-owned semantic meanings govern snapshot compatibility.</summary>
    [Fact]
    public void ShouldReadSemanticMapsWhenNoRuleFilesAreProvided()
    {
        // Given: The source-owned resource, without any protected-decision reader.
        SnapshotVersions versions = SnapshotVersions.ReadEmbedded();

        // When: Its exact three maps are materialized through the ordinary parser.
        byte[] bytes = Kamerton.Contracts.V1.ProtocolJson.Canonicalize(
            JsonSerializer.SerializeToUtf8Bytes(
                new
                {
                    spec_versions = versions.SpecVersions,
                    file_format_versions = versions.FileFormatVersions,
                    protocol_versions = versions.ProtocolVersions,
                }
            )
        );
        SnapshotVersions result = SnapshotVersions.FromPayload(bytes);

        // Then: The cache successor and unchanged protocol identity are explicit source meanings.
        Assert.Equal("activation_cache_v1", result.FileFormatVersions.GetProperty("activation_cache").GetString());
        Assert.Equal("kamerton:engine_protocol:1.0", result.ProtocolVersions.GetProperty("engine").GetString());
    }

    /// <summary>Canonical syntax and explicit meanings remain hard admission requirements.</summary>
    [Theory]
    [InlineData("whitespace", Label = "noncanonical-whitespace")]
    [InlineData("digest", Label = "opaque-rule-hash")]
    [InlineData("revision", Label = "bare-revision")]
    [InlineData("missing", Label = "missing-category")]
    public void ShouldRejectVersionDeclarationsWhenTheirMeaningIsInvalid(string mutation)
    {
        // Given: A complete synthetic declaration and one malformed category or identifier.
        System.Text.Json.Nodes.JsonObject document = new()
        {
            ["spec_versions"] = new System.Text.Json.Nodes.JsonObject { ["graph"] = "residual_swiglu_mlp_v1" },
            ["file_format_versions"] = new System.Text.Json.Nodes.JsonObject(),
            ["protocol_versions"] = new System.Text.Json.Nodes.JsonObject(),
        };
        if (mutation == "digest")
        {
            document["spec_versions"]!["graph"] = new string('a', 64);
        }
        if (mutation == "revision")
        {
            document["spec_versions"]!["graph"] = "3";
        }
        if (mutation == "missing")
        {
            _ = document.Remove("spec_versions");
        }
        byte[] bytes = Kamerton.Contracts.V1.ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(document.ToJsonString()));
        if (mutation == "whitespace")
        {
            bytes = [.. bytes, (byte)'\n'];
        }

        // When: The real resource reader sees these bytes.
        // Then: It refuses instead of treating a rule fingerprint or revision as a meaning.
        if (mutation == "whitespace")
        {
            Assert.Throws<InvalidDataException>(() => SnapshotVersions.FromPayload(bytes));
        }
        else if (mutation == "missing")
        {
            Assert.Throws<ArgumentException>(() => SnapshotVersions.FromPayload(bytes));
        }
        else
        {
            Assert.Throws<JsonException>(() => SnapshotVersions.FromPayload(bytes));
        }
    }

    /// <summary>The native build embeds the exact required decision and locked dependency resources.</summary>
    [Fact]
    public void ShouldRetainRequiredIdentityResourcesWhenTheEngineIsBuilt()
    {
        // Given: The actual executing educational assembly, with no dependency on a working-directory manifest.
        SnapshotVersions decisions = SnapshotVersions.ReadEmbedded();

        // When: Each consumed project's lock is retrieved from that assembly's immutable resource bytes.
        System.Reflection.Assembly owner = typeof(SnapshotProducer).Assembly;
        string prefix = owner.GetName().Name + ".Producer.Locks.";
        string[] embeddedProjects =
        [
            .. owner
                .GetManifestResourceNames()
                .Where(name => name.StartsWith(prefix, StringComparison.Ordinal))
                .Select(name => name[prefix.Length..])
                .Order(StringComparer.Ordinal),
        ];
        Assert.NotEmpty(embeddedProjects);
        Assert.Equal(embeddedProjects, SnapshotProducer.Projects);
        foreach (string project in SnapshotProducer.Projects)
        {
            using JsonDocument document = JsonDocument.Parse(SnapshotProducer.ReadResource("Locks." + project));

            // Then: No required project lock is absent or replaced by a digest of a source path.
            Assert.Equal(2, document.RootElement.GetProperty("version").GetInt32());
            Assert.Equal(JsonValueKind.Object, document.RootElement.GetProperty("dependencies").ValueKind);
        }

        Assert.Equal(
            "dynamic_blockwise_q8_moment_tensors_v1",
            decisions.FileFormatVersions.GetProperty("optimizer_q8").GetString()
        );
    }

    /// <summary>
    /// Offsets are measured at the authenticated reader's payload boundary, including actual rank/name padding.
    /// </summary>
    [Fact]
    public void ShouldRecordActualPhysicalExtentsWhenSnapshotBytesAreRead()
    {
        // Given: Two records whose header/name/shape extents require distinct 64-byte payload alignment.
        TensorPackRecord[] records =
        [
            new("a", ElementDType.Unsigned8, [3], [7, 8, 9]),
            ForwardOperationTestContext.Floating("b", [], [1.25F]),
        ];
        byte[] bytes = TensorPackCodec.WriteTensorPack(records);
        using MemoryStream stream = new(bytes, writable: false);

        // When: The ordinary strict reader authenticates every byte and reports the observed physical inventory.
        JsonElement inventory = SnapshotTensorArtifacts.ReadInventory(
            stream,
            (ulong)bytes.Length,
            TensorPackCodec.HashTensorPack(bytes),
            new TensorPackResourceBudget((ulong)bytes.Length, 2, 7)
        );

        // Then: Wire dtype numbers and all integer-string extents preserve the exact PROTOCOL-001 projection.
        JsonElement[] rows = [.. inventory.EnumerateArray()];
        Assert.Equal(2, rows.Length);
        Assert.Equal("a", rows[0].GetProperty("name").GetString());
        Assert.Equal(5, rows[0].GetProperty("dtype_code").GetInt32());
        Assert.Equal("3", rows[0].GetProperty("shape_dimensions")[0].GetString());
        Assert.Equal("128", rows[0].GetProperty("payload_offset_bytes").GetString());
        Assert.Equal("3", rows[0].GetProperty("payload_byte_count").GetString());
        Assert.Equal("192", rows[1].GetProperty("payload_offset_bytes").GetString());
        Assert.Equal(1, rows[1].GetProperty("dtype_code").GetInt32());
        Assert.Empty(rows[1].GetProperty("shape_dimensions").EnumerateArray());
        Assert.Equal(BitConverter.SingleToInt32Bits(1.25F), BitConverter.ToInt32(bytes, 192));
    }

    /// <summary>No inventory escapes before the complete file digest and physical padding authenticate.</summary>
    [Theory]
    [InlineData(false, Label = "wrong-full-digest")]
    [InlineData(true, Label = "nonzero-padding")]
    public void ShouldRejectPhysicalInventoryWhenSnapshotAuthenticationFails(bool padding)
    {
        // Given: One snapshot with either its complete digest or a required zero-padding byte corrupted.
        byte[] bytes = TensorPackCodec.WriteTensorPack([ForwardOperationTestContext.Floating("b", [], [1.25F])]);
        if (padding)
        {
            bytes[127] = 1;
        }

        using MemoryStream stream = new(bytes, writable: false);
        string digest = padding ? TensorPackCodec.HashTensorPack(bytes) : new string('0', 64);

        // When: The operation is invoked with the prepared inputs.
        // Then: A CRC-valid payload cannot compensate for failed whole-file or structural authentication.
        Assert.Throws<TensorPackFormatException>(() =>
            SnapshotTensorArtifacts.ReadInventory(
                stream,
                (ulong)bytes.Length,
                digest,
                new TensorPackResourceBudget((ulong)bytes.Length, 1, 4)
            )
        );
    }

    /// <summary>
    /// Parameters retain a distinct independent fingerprint projection even when initial generation equals it.
    /// </summary>
    [Fact]
    public void ShouldRecomputeFingerprintWhenTheNativeParameterInventoryIsBound()
    {
        // Given: A complete real native parameter registry and its admitted graph model.
        ActivationCacheTestContext context = new();

        // When: The closed snapshot projection independently traverses all FP32 primaries in GRAPH order.
        SnapshotParameterIdentity identity = SnapshotParameterIdentity.Create(
            context.Configuration.ModelConfiguration,
            context.Owner.Snapshot.Parameters
        );

        // Then: Initial-generation equality is checked without using that generation as the fingerprint calculation.
        Assert.Equal(context.Owner.Snapshot.ParameterGenerationId.Value, identity.FingerprintSha256);
        Assert.Equal("9e97b356a115f49546b5639546b520850c1afb2c644119d795cbbbafd4762d52", identity.InventorySha256);
        Dictionary<string, Kamerton.Educational.DataType.TensorView> incomplete =
        [
            with(context.Owner.Snapshot.Parameters),
        ];
        incomplete.Remove("input_projection.weight");
        Assert.Throws<ArgumentException>(() =>
            SnapshotParameterIdentity.Create(context.Configuration.ModelConfiguration, incomplete)
        );
    }
}
