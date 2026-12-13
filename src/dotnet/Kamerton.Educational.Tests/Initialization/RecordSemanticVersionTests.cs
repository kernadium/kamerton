using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Tests.Neurons.ResetEvent;
using Xunit;

namespace Kamerton.Educational.Tests.Initialization;

/// <summary>Init and reset records admit only their current uniform semantic shape.</summary>
public sealed class RecordSemanticVersionTests
{
    /// <summary>Both current record codecs preserve semantic meanings and exact bytes.</summary>
    /// <param name="reset">Whether the event rather than initialization codec is used.</param>
    [Theory]
    [InlineData(false, Label = "initialization")]
    [InlineData(true, Label = "reset")]
    public void ShouldRoundTripCurrentShapeWhenUniformMeaningsArePresent(bool reset)
    {
        // Given: A complete ordinary record with source-owned uniform meanings.
        byte[] payload = Payload(reset);

        // When: Its actual public or family-shared decoder authenticates the record.
        byte[] restored = DecodeAndEncode(reset, payload);

        // Then: No rule-file fingerprint, metadata synthesis or alternate shape is used.
        Assert.Equal(payload, restored);
        JsonObject document = JsonNode.Parse(payload)!.AsObject();
        Assert.False(document.ContainsKey(reset ? "decision_sha256" : "prng_decision"));
        Assert.NotNull(document["spec_versions"]!["initialization"]);
        Assert.Equal(reset ? 14 : 10, document.Count);
    }

    /// <summary>Honest byte hashes do not authorize alternate shapes or foreign meanings.</summary>
    /// <param name="reset">Whether the event rather than initialization codec is used.</param>
    /// <param name="mutation">The exact shape or semantic violation.</param>
    [Theory]
    [InlineData(false, "flat-fields", Label = "init-flat-fields")]
    [InlineData(true, "flat-fields", Label = "reset-flat-fields")]
    [InlineData(false, "missing", Label = "init-missing-meaning")]
    [InlineData(true, "missing", Label = "reset-missing-meaning")]
    [InlineData(false, "unknown", Label = "init-unknown-meaning")]
    [InlineData(true, "unknown", Label = "reset-unknown-meaning")]
    [InlineData(false, "different", Label = "init-foreign-meaning")]
    [InlineData(true, "different", Label = "reset-foreign-meaning")]
    [InlineData(false, "revision", Label = "init-rule-revision")]
    [InlineData(true, "revision", Label = "reset-rule-revision")]
    [InlineData(false, "digest", Label = "init-rule-fingerprint")]
    [InlineData(true, "digest", Label = "reset-rule-fingerprint")]
    public void ShouldRefuseCurrentAdmissionWhenShapeOrMeaningDiffers(bool reset, string mutation)
    {
        // Given: Exactly one honestly hashed mutation of a current ordinary record.
        JsonObject document = JsonNode.Parse(Payload(reset))!.AsObject();
        JsonObject specs = document["spec_versions"]!.AsObject();
        if (mutation == "flat-fields")
        {
            _ = document.Remove("spec_versions");
            _ = document.Remove("file_format_versions");
            _ = document.Remove("protocol_versions");
            document[reset ? "decision_sha256" : "prng_decision"] = new JsonObject();
        }
        else if (mutation == "missing")
        {
            _ = specs.Remove("graph");
        }
        else if (mutation == "unknown")
        {
            specs["unknown"] = "unknown_v1";
        }
        else
        {
            specs["graph"] =
                mutation == "revision" ? "7"
                : mutation == "digest" ? new string('0', 64)
                : "foreign_graph_v1";
        }
        byte[] payload = ProtocolJson.Canonicalize(System.Text.Json.JsonSerializer.SerializeToUtf8Bytes(document));

        // When: The actual decoder reaches closed fields and uniform map admission.
        // Then: No genuine action, seed, payload or lineage can launder foreign semantics.
        if (reset)
        {
            Assert.Throws<OptimizerException>(() => DecodeAndEncode(true, payload));
        }
        else
        {
            Assert.Throws<InitializationRecordException>(() => DecodeAndEncode(false, payload));
        }
    }

    private static byte[] Payload(bool reset)
    {
        if (reset)
        {
            return NeuronResetEventCodec.Encode(NeuronResetEventTestContext.CreateEvent());
        }
        ArtifactReference parameters = new(
            "initial_parameters",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "parameters.tpk",
            "1",
            new string('a', 64)
        );
        InitializationRecord record = new(
            new string('b', 64),
            "0x0000000000000123",
            ConsumedVersions.InitializationRecord(),
            parameters,
            new string('c', 64),
            null
        );
        return InitializationRecordCodec.Encode(record);
    }

    private static byte[] DecodeAndEncode(bool reset, byte[] payload)
    {
        string digest = InitializationRecordCodec.ComputeSha256(payload);
        return reset
            ? NeuronResetEventCodec.Encode(NeuronResetEventCodec.Decode(payload, digest))
            : InitializationRecordCodec.Encode(InitializationRecordCodec.Parse(payload, payload.Length, digest));
    }
}
