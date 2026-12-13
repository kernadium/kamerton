using System;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Tests.Selftest;
using Xunit;

namespace Kamerton.Educational.Tests.ScalarConversions;

/// <summary>Authored metadata parser controls, independent of numerical KAT answers.</summary>
public sealed class ScalarConversionGenerationTests
{
    /// <summary>Generator names, input paths and meanings survive disposal and caller mutation.</summary>
    [Fact]
    public void ShouldCaptureInputsAndMeaningsWhenMetadataIsValid()
    {
        // Given: authored metadata with actual consumer-owned semantic maps.
        JsonObject value = CurrentGenerationTestSupport.Current();
        ScalarConversionKatGenerationIdentity identity;
        // When: the parser captures the document, then the caller mutates its source.
        using (JsonDocument document = CurrentGenerationTestSupport.Document(value))
        {
            identity = ScalarConversionKatGeneration.Parse(document.RootElement);
        }
        value["spec_versions"]!["graph"] = "changed_after_capture_v1";
        value["input_files"]![0] = "changed.json";
        // Then: the stored metadata is an independent snapshot, not caller-owned arrays.
        Assert.Equal("authored_generator_v1", identity.GeneratorId);
        Assert.Equal("authored_numerics_v1", identity.CanonicalNumericsId);
        Assert.Equal(ConsumedVersions.ReadCore(), identity.ConsumedVersions);
        Assert.Equal(["spec/decisions/GRAPH-001.json", "spec/versions.json"], identity.InputFiles);
    }

    /// <summary>Known unused meanings do not become all-consumer requirements.</summary>
    [Fact]
    public void ShouldPreserveUnusedMeaningWhenConsumedVersionsMatch()
    {
        // Given: a known format not consumed by this native reader.
        JsonObject value = CurrentGenerationTestSupport.Current();
        value["file_format_versions"]!["suite_manifest"] = "authored_unused_suite_v2";
        using JsonDocument document = CurrentGenerationTestSupport.Document(value);
        // When: the shared guard checks only the consumer's actual subset.
        ScalarConversionKatGenerationIdentity identity = ScalarConversionKatGeneration.Parse(document.RootElement);
        // Then: the declared unused meaning is preserved, not normalized.
        Assert.Equal(
            "authored_unused_suite_v2",
            identity.ConsumedVersions.FileFormatVersions.GetProperty("suite_manifest").GetString()
        );
    }

    /// <summary>Closed fields, semantic maps and canonical input filenames are all enforced.</summary>
    /// <param name="fault">One independently authored defect.</param>
    [Theory]
    [InlineData("missing-generator", Label = "missing-generator")]
    [InlineData("invalid-generator", Label = "invalid-generator")]
    [InlineData("missing-specs", Label = "missing-category")]
    [InlineData("wrong-consumed-spec", Label = "incompatible-used-meaning")]
    [InlineData("missing-consumed-format", Label = "missing-used-meaning")]
    [InlineData("unknown-meaning", Label = "unknown-meaning")]
    [InlineData("nonstring-meaning", Label = "numeric-meaning")]
    [InlineData("empty-inputs", Label = "empty-inputs")]
    [InlineData("nonarray-inputs", Label = "nonarray-inputs")]
    [InlineData("duplicate-input", Label = "duplicate-input")]
    [InlineData("unordered-inputs", Label = "unordered-inputs")]
    [InlineData("absolute-input", Label = "absolute-input")]
    [InlineData("traversal-input", Label = "traversal-input")]
    [InlineData("extra-field", Label = "extra-field")]
    public void ShouldRefuseGenerationWhenMetadataIsInvalid(string fault)
    {
        // Given: valid metadata changed in exactly the named way.
        JsonObject value = CurrentGenerationTestSupport.Current();
        ApplyMetadataFault(value, fault);
        using JsonDocument document = CurrentGenerationTestSupport.Document(value);
        // When: the real parser consumes the metadata with the named defect.
        // Then: parsing refuses before it returns a metadata value.
        Assert.Throws<InvalidDataException>(() => ScalarConversionKatGeneration.Parse(document.RootElement));
    }

    private static void ApplyMetadataFault(JsonObject value, string fault)
    {
        switch (fault)
        {
            case "missing-generator":
                value.Remove("generator_id");
                break;
            case "invalid-generator":
                value["generator_id"] = "not an identifier";
                break;
            case "missing-specs":
                value.Remove("spec_versions");
                break;
            case "wrong-consumed-spec":
                value["spec_versions"]!["graph"] = "different_graph_v2";
                break;
            case "missing-consumed-format":
                value["file_format_versions"]!.AsObject().Remove("tensorpack");
                break;
            case "unknown-meaning":
                value["spec_versions"]!["unknown_meaning"] = "unknown_law_v1";
                break;
            case "nonstring-meaning":
                value["protocol_versions"]!["engine"] = 1;
                break;
            case "extra-field":
                value["unknown_field"] = "unknown";
                break;
            default:
                ApplyInputFilesFault(value, fault);
                break;
        }
    }

    private static void ApplyInputFilesFault(JsonObject value, string fault)
    {
        value["input_files"] = fault switch
        {
            "empty-inputs" => new JsonArray(),
            "nonarray-inputs" => (JsonNode)"spec/input.json",
            "duplicate-input" => new JsonArray("spec/a.json", "spec/a.json"),
            "unordered-inputs" => new JsonArray("spec/b.json", "spec/a.json"),
            "absolute-input" => new JsonArray("/outside.json"),
            "traversal-input" => new JsonArray("../outside.json"),
            _ => throw new ArgumentException("Unknown metadata defect.", nameof(fault)),
        };
    }

    /// <summary>Duplicate object fields cannot hide behind name-set equality.</summary>
    [Fact]
    public void ShouldRefuseGenerationWhenAFieldIsDuplicated()
    {
        // Given: complete metadata plus a second generator_id field.
        string original = Encoding.UTF8.GetString(
            CurrentGenerationTestSupport.Bytes(CurrentGenerationTestSupport.Current())
        );
        using JsonDocument document = JsonDocument.Parse("{\"generator_id\":\"shadow\"," + original[1..]);
        // When: the real parser consumes the object with a duplicated field.
        // Then: duplicate ingress refuses before a metadata value is returned.
        Assert.Throws<InvalidDataException>(() => ScalarConversionKatGeneration.Parse(document.RootElement));
    }
}
