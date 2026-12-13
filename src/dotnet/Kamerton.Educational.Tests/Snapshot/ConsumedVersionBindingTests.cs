using System;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Educational.Tests.Selftest;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.Educational.Tests.Snapshot;

/// <summary>Compatibility uses exact consumed meanings while original evidence retains its own hashes.</summary>
public sealed class ConsumedVersionBindingTests
{
    /// <summary>Generation provenance is not the native consumer's declaration of consumed formats.</summary>
    [Theory]
    [InlineData(false, Label = "known-unconsumed-generation-meaning")]
    [InlineData(true, Label = "unknown-generation-meaning")]
    public void ShouldPreserveOriginalGenerationWhenOnlyKnownUnconsumedMeaningsArePresent(bool unknown)
    {
        // Given: The actual native subset and a generation carrying one additional meaning.
        SnapshotVersions versions = SnapshotVersions.ReadEmbedded();
        JsonObject generation = new()
        {
            ["spec_versions"] = JsonNode.Parse(versions.SpecVersions.GetRawText()),
            ["file_format_versions"] = JsonNode.Parse(versions.FileFormatVersions.GetRawText()),
            ["protocol_versions"] = JsonNode.Parse(versions.ProtocolVersions.GetRawText()),
        };
        generation["file_format_versions"]![unknown ? "unknown_format" : "suite_manifest"] = "unconsumed_format_v9";
        JsonElement original = JsonSerializer.SerializeToElement(generation);
        string bytes = original.GetRawText();

        // When: The shared family compatibility validator checks the exact native read subset.
        // Then: Unknown meanings refuse; known unconsumed provenance stays exact without widening snapshots.
        if (unknown)
        {
            Assert.Throws<JsonException>(() => versions.RequireGenerationCompatible(original));
        }
        else
        {
            versions.RequireGenerationCompatible(original);
            Assert.Equal(bytes, original.GetRawText());
            Assert.Throws<JsonException>(() => versions.RequireCompatible(original));
            Assert.False(versions.FileFormatVersions.TryGetProperty("suite_manifest", out _));
        }
    }

    /// <summary>Absence of a public commit never becomes an internal repository identity.</summary>
    [Fact]
    public void ShouldRetainNullPublicCommitWhenTheConsumedInputTreeIsProvided()
    {
        // Given: An independently captured input tree without any designated public snapshot.
        string tree = new('2', 40);

        // When: The producer captures the explicit source declaration.
        SnapshotSourceContext source = SnapshotSourceContext.FromValues(null, tree)!;

        // Then: A tree remains required and no private HEAD is substituted for the missing public value.
        Assert.Null(source.Commit);
        Assert.Equal(tree, source.Tree);
        Assert.Null(SnapshotSourceContext.FromValues(null, null));
    }

    /// <summary>Missing, unknown and different consumed meanings refuse rather than weakening the comparison.</summary>
    [Theory]
    [InlineData("missing", Label = "missing-consumed-meaning")]
    [InlineData("extra", Label = "unknown-consumed-meaning")]
    [InlineData("different", Label = "different-consumed-meaning")]
    public void ShouldRejectSnapshotCompatibilityWhenConsumedMeaningsDiffer(string mutation)
    {
        // Given: The real embedded maps with exactly one mismatch in the consumed protocol category.
        SnapshotVersions expected = SnapshotVersions.ReadEmbedded();
        JsonObject document = new()
        {
            ["spec_versions"] = JsonNode.Parse(expected.SpecVersions.GetRawText()),
            ["file_format_versions"] = JsonNode.Parse(expected.FileFormatVersions.GetRawText()),
            ["protocol_versions"] = JsonNode.Parse(expected.ProtocolVersions.GetRawText()),
        };
        JsonObject protocols = document["protocol_versions"]!.AsObject();
        if (mutation == "missing")
        {
            _ = protocols.Remove("engine");
        }
        if (mutation == "extra")
        {
            protocols["unknown"] = "unknown_protocol_v1";
        }
        if (mutation == "different")
        {
            protocols["engine"] = "kamerton:engine_protocol:9.0";
        }
        JsonElement actual = JsonSerializer.SerializeToElement(document);

        // When: The actual cache admission compatibility helper compares all declared meanings.
        // Then: A well-formed but incompatible map never passes as the compiled meaning set.
        if (mutation == "different")
        {
            Assert.Throws<ArgumentException>(() => expected.RequireCompatible(actual));
        }
        else
        {
            Assert.Throws<JsonException>(() => expected.RequireCompatible(actual));
        }
    }

    /// <summary>Generator inputs name source files without reproducing their repository fingerprints.</summary>
    [Fact]
    public void ShouldAuthenticateGeneratorInputsWhenTheirCanonicalNamesAreProvided()
    {
        // Given: a complete authored inventory with an independent generator input name.
        JsonObject document = SelftestInventoryTestData.Document();
        document["generation_identity"]!["input_files"] = new JsonArray("canonical-reference/generate.py");
        // When: inventory and runtime payload authentication execute under the current semantic maps.
        SelftestFixtureInventory inventory = SelftestInventoryTestData.Authenticate(document);
        // Then: valid provenance names do not replace or bypass actual artifact completeness.
        Assert.NotNull(inventory);
    }
}
