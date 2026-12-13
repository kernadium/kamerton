using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Forward;
using Xunit;

namespace Kamerton.Optimized.Tests.Reset;

/// <summary>Real-process reset leaf authentication and exact semantic/encoding refusal boundaries.</summary>
public sealed class OptimizedResetSelectionTests
{
    /// <summary>
    /// The byte-array wrapper retains the standard decoder's null failure instead of admitting an empty span.
    /// </summary>
    [Fact]
    public void ShouldPreserveNullRefusalWhenOptimizedSelectionPayloadIsMissing()
    {
        // Given: The original byte-array decoder rejects null before UTF8 or canonical JSON admission.
        ArgumentNullException original = Assert.Throws<ArgumentNullException>(() =>
            new UTF8Encoding(false, true).GetCharCount((byte[])null!)
        );
        // When: The optimized wrapper receives the same missing payload after extraction.
        ArgumentNullException actual = Assert.Throws<ArgumentNullException>(() =>
            OptimizedTrainingInputs.CanonicalSelection(null!)
        );
        // Then: Both the argument name and exact runtime-formatted message remain unchanged.
        Assert.Equal(original.ParamName, actual.ParamName);
        Assert.Equal(original.Message, actual.Message);
    }

    /// <summary>
    /// Both byte-validation failures retain optimized diagnostics without changing reset field admission.
    /// </summary>
    [Fact]
    public void ShouldKeepOptimizedMessagesWhenSelectionBytesFailEncodingOrCanonicalization()
    {
        // Given: Malformed UTF8 and a separately valid JSON object with noncanonical leading whitespace.
        byte[] malformed = [0xFF];
        byte[] noncanonical = Encoding.UTF8.GetBytes(" {\"selected_coordinates\":[]}");
        // When: The existing optimized wrapper calls the one shared byte-admission mechanism.
        JsonException encoding = Assert.Throws<JsonException>(() =>
            OptimizedTrainingInputs.CanonicalSelection(malformed)
        );
        JsonException canonical = Assert.Throws<JsonException>(() =>
            OptimizedTrainingInputs.CanonicalSelection(noncanonical)
        );
        // Then: Its original messages and decoder cause remain distinct, with no semantic normalization.
        Assert.Equal("Selection must contain strict UTF-8.", encoding.Message);
        Assert.IsType<DecoderFallbackException>(encoding.InnerException);
        Assert.Equal("Selection must contain exact RFC 8785 bytes.", canonical.Message);
        Assert.Null(canonical.InnerException);
    }

    /// <summary>Semantic invalidity is usage, while malformed or noncanonical bytes remain format errors.</summary>
    [Theory]
    [InlineData("{\"selected_coordinates\":[]}", 2, Label = "empty")]
    [InlineData("{\"selected_coordinates\":{}}", 2, Label = "not-array")]
    [InlineData(
        "{\"selected_coordinates\":[{\"block_number\":\"0\",\"intermediate_index\":\"1\"},{\"block_number\":\"0\",\"intermediate_index\":\"1\"}]}",
        2,
        Label = "duplicate"
    )]
    [InlineData(
        "{\"selected_coordinates\":[{\"block_number\":\"0\",\"intermediate_index\":\"1\"},{\"block_number\":\"0\",\"intermediate_index\":\"0\"}]}",
        2,
        Label = "descending"
    )]
    [InlineData(
        "{\"selected_coordinates\":[{\"block_number\":\"2\",\"intermediate_index\":\"0\"}]}",
        2,
        Label = "block-bound"
    )]
    [InlineData(
        "{\"selected_coordinates\":[{\"block_number\":\"0\",\"intermediate_index\":\"2\"}]}",
        2,
        Label = "intermediate-bound"
    )]
    [InlineData(
        "{\"selected_coordinates\":[{\"block_number\":\"00\",\"intermediate_index\":\"0\"}]}",
        2,
        Label = "leading-zero"
    )]
    [InlineData(
        "{\"selected_coordinates\":[{\"block_number\":0,\"intermediate_index\":\"0\"}]}",
        2,
        Label = "numeric-coordinate"
    )]
    [InlineData(
        "{\"selected_coordinates\":[{\"block_number\":\"-1\",\"intermediate_index\":\"0\"}]}",
        2,
        Label = "negative-coordinate"
    )]
    [InlineData(
        "{\"selected_coordinates\":[{\"block_number\":\"0\",\"extra\":\"0\",\"intermediate_index\":\"0\"}]}",
        2,
        Label = "unknown-coordinate-field"
    )]
    [InlineData("{\"selected_coordinates\":[{\"block_number\":\"0\"}]}", 2, Label = "missing-coordinate-field")]
    [InlineData("{\"legacy_coordinates\":[]}", 2, Label = "unknown-root-field")]
    [InlineData("[\"0\"]", 2, Label = "root-not-object")]
    [InlineData("{\"selected_coordinates\":[", 4, Label = "malformed")]
    [InlineData("{ \"selected_coordinates\":[]}", 4, Label = "noncanonical")]
    [InlineData("{\"selected_coordinates\":[],\"selected_coordinates\":[]}", 4, Label = "duplicate-json-key")]
    public async Task ShouldRefuseBeforeMaterializationWhenAuthenticatedResetSelectionIsInvalid(
        string selection,
        int expectedExit
    )
    {
        // Given: Authenticated selection bytes with one explicit encoding or semantic defect.
        using OptimizedResetProcessContext context = new();
        context.Selection(selection);
        Dictionary<string, byte[]> before = context.Process.InputBytes();

        // When: The actual reset apphost parses the request-local action.
        Assert.Equal(expectedExit, await context.State.Run());

        // Then: Typed failure is published without modifying source state or emitting any reset member.
        RequireFailure(context, expectedExit);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
    }

    /// <summary>Authenticating a digest does not make invalid UTF-8 a valid reset action.</summary>
    [Fact]
    public async Task ShouldRejectStrictUtf8WhenResetLeafContainsInvalidBytes()
    {
        // Given: A correctly hashed but invalid UTF-8 selection payload.
        using OptimizedResetProcessContext context = new();
        context.State.WriteArtifact("reset_selection", [0xFF], ProtocolConstants.ContractId);

        // When: The actual apphost authenticates and decodes the selection.
        Assert.Equal(4, await context.State.Run());

        // Then: It reports format failure and publishes no reset state.
        RequireFailure(context, 4);
    }

    internal static void RequireFailure(OptimizedResetProcessContext context, int exit)
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        JsonElement report = document.RootElement;
        Assert.Equal(exit, report.GetProperty("exit_code").GetInt32());
        Assert.Equal(
            exit == 2 ? "usage_or_configuration_error" : "io_or_format_error",
            report.GetProperty("status").GetString()
        );
        Assert.Empty(report.GetProperty("outputs").EnumerateArray());
        Assert.Equal(JsonValueKind.Null, report.GetProperty("provenance").GetProperty("update_evidence").ValueKind);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
    }
}
