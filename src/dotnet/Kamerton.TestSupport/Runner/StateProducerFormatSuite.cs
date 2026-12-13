using System;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Xunit;

namespace Kamerton.TestSupport.Runner;

/// <summary>
/// Malformed persisted producer strings are format errors, not execution failures or identity mismatches.
/// </summary>
public abstract class StateProducerFormatSuite
{
    /// <summary>Content identity strings are checked before either ordinary or reconstructed phase use.</summary>
    [Theory]
    [InlineData("name", false, Label = "numeric-input-name")]
    [InlineData("name", true, Label = "null-input-name")]
    [InlineData("contract_id", false, Label = "numeric-input-contract")]
    [InlineData("contract_id", true, Label = "null-input-contract")]
    [InlineData("media_type", false, Label = "numeric-input-media")]
    [InlineData("media_type", true, Label = "null-input-media")]
    public async Task ShouldRejectGradientReportWhenContentIdentityStringHasWrongType(string field, bool nullValue)
    {
        // Given: A real gradient producer with one authenticated malformed content identity.
        // When: Ordinary apply interprets the retained phase identity.
        int exitCode = await RunMutatedGradientReportAsync(report =>
            report["provenance"]!["snapshots"]![0]!["input_artifact_identities"]![0]![field] = nullValue
                ? null
                : JsonValue.Create(7)
        );

        // Then: The malformed JSON refuses before optimizer work and publishes no state.
        Assert.Equal(4, exitCode);
    }

    /// <summary>A persisted gradient type cannot be interpreted as a string by implicit JSON conversion.</summary>
    [Theory]
    [InlineData(false, Label = "numeric-snapshot-type")]
    [InlineData(true, Label = "null-snapshot-type")]
    public async Task ShouldRejectGradientReportWhenSnapshotTypeIsNotAString(bool nullValue)
    {
        // Given: A real backward producer with one reauthenticated malformed snapshot discriminator.
        // When: The ordinary apply process consumes that exact report.
        int exitCode = await RunMutatedGradientReportAsync(report =>
            report["provenance"]!["snapshots"]![0]!["snapshot_identity"]!["type"] = nullValue
                ? null
                : JsonValue.Create(7)
        );

        // Then: Format refusal publishes nothing and retains no untrusted state authority.
        Assert.Equal(4, exitCode);
    }

    /// <summary>Unsupported persisted producer versions are format errors, not request-version errors.</summary>
    [Fact]
    public async Task ShouldRejectStateReportWhenPersistedProtocolVersionIsUnsupported()
    {
        // Given: Actual produced state with an authenticated report carrying an unsupported contract version.
        // When: The next ordinary state operation decodes the persisted producer.
        int exitCode = await RunMutatedSingleStepStateReportAsync(report =>
            report["contract_id"] = "kamerton:engine_protocol:99.0"
        );

        // Then: Exit 4 precedes authority adoption and no next-state artifacts escape.
        Assert.Equal(4, exitCode);
    }

    /// <summary>Finite binary64 loss text must preserve the actual FP32 value exactly, not round into it.</summary>
    [Theory]
    [InlineData(false, 2, Label = "inexact-binary64-loss")]
    [InlineData(true, 2, Label = "out-of-range-fp32-loss")]
    public async Task ShouldRejectProducerWhenLossIsNotAnExactStoredScalar(bool overflow, int expectedExit)
    {
        // Given: Real train output with only its stored scalar loss claim changed.
        // When: The real consumer interprets the authenticated producer's numerical claim.
        int exitCode = await RunMutatedSingleStepStateReportAsync(report =>
            report["provenance"]!["train_steps"]![0]!["loss"] = overflow ? double.MaxValue : 0.1
        );

        // Then: Typed format/contradiction refusal publishes no adopted state.
        Assert.Equal(expectedExit, exitCode);
    }

    /// <summary>
    /// Null and numeric fields refuse before generation adoption, across actual train producer/consumer processes.
    /// </summary>
    [Theory]
    [InlineData("step_ordinal", false, Label = "numeric-ordinal")]
    [InlineData("step_ordinal", true, Label = "null-ordinal")]
    [InlineData("incoming_parameter_generation_id", false, Label = "numeric-incoming")]
    [InlineData("incoming_parameter_generation_id", true, Label = "null-incoming")]
    [InlineData("outgoing_parameter_generation_id", false, Label = "numeric-outgoing")]
    [InlineData("outgoing_parameter_generation_id", true, Label = "null-outgoing")]
    [InlineData("before", false, Label = "numeric-before-generation")]
    [InlineData("before", true, Label = "null-before-generation")]
    [InlineData("loss", false, Label = "string-loss")]
    [InlineData("loss", true, Label = "null-loss")]
    public async Task ShouldPublishFormatErrorWhenProducerStringHasWrongJsonType(string field, bool nullValue)
    {
        // Given: A real two-step producer and one reauthenticated malformed persisted field.
        // When: The real consumer authenticates and decodes that exact producer report.
        int exitCode = await RunMutatedTwoStepStateReportAsync(report =>
        {
            JsonNode parent =
                field == "before"
                    ? report["provenance"]!["update_evidence"]!["before"]!
                    : report["provenance"]!["train_steps"]![1]!;
            parent[field == "before" ? "parameter_generation_id" : field] =
                nullValue ? null
                : field == "loss" ? JsonValue.Create("7")
                : JsonValue.Create(7);
        });

        // Then: Exit 4 retains no untrusted source authority or partial output and changes no source byte.
        Assert.Equal(4, exitCode);
    }

    internal abstract Task<int> RunMutatedGradientReportAsync(Action<JsonObject> mutate);

    internal abstract Task<int> RunMutatedSingleStepStateReportAsync(Action<JsonObject> mutate);

    internal abstract Task<int> RunMutatedTwoStepStateReportAsync(Action<JsonObject> mutate);
}
