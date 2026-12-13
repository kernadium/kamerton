using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Tests.TrainStep;
using Xunit;

namespace Kamerton.Optimized.Tests.Forward;

/// <summary>
/// Optional forward cache and producer-state roles retain explicit admission and authenticated provenance.
/// </summary>
public sealed class OptimizedForwardVariantTests
{
    /// <summary>Cache export is available with or without loss.</summary>
    [Theory]
    [InlineData("cache", Label = "activation-cache-output")]
    [InlineData("prediction-cache", Label = "cache-without-loss-or-target")]
    public async Task ShouldAuthenticateCacheVariantWhenOptionalForwardRolesAreSelected(string variant)
    {
        // Given: A lawful forward cache envelope with or without a target and loss.
        using OptimizedForwardProcessContext context = new(
            loss: variant == "prediction-cache" ? null : "mean_squared_error"
        );
        context.DeclareOutput("activation_cache");
        Dictionary<string, byte[]> before = context.InputBytes();

        // When: The executable authenticates all supplied producer state and emits actual retained-cache bytes.
        int exit = await context.Run(environment: OptimizedTrainStepProcessContext.SourceEnvironment);

        // Then: Valid cache variants succeed and retain one authenticated numerical snapshot.
        Assert.Equal(0, exit);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        Assert.True(File.Exists(context.OutputPath("activation_cache")));
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        Assert.Single(report.RootElement.GetProperty("provenance").GetProperty("snapshots").EnumerateArray());
    }

    /// <summary>An invalid optional producer report refuses without numerical artifacts.</summary>
    [Fact]
    public async Task ShouldPublishNoCacheWhenOptionalProducerReportIsMalformed()
    {
        // Given: A valid cache-output request with an independently malformed optional producer report.
        using OptimizedForwardProcessContext context = new();
        context.DeclareOutput("activation_cache");
        AddDeferredJsonRole(context, "parameter_state_report");
        Dictionary<string, byte[]> before = context.InputBytes();

        // When: The executable authenticates that optional source authority.
        int exit = await context.Run(environment: OptimizedTrainStepProcessContext.SourceEnvironment);

        // Then: Format failure is explicit, inputs are immutable, and no cache or numerical outputs are published.
        Assert.Equal(4, exit);
        RequireReport(context, "io_or_format_error", 4, "invalid_forward_artifact", null);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        OptimizedForwardFailureTests.RequireNoOutputs(context);
    }

    /// <summary>
    /// Malformed deferred-role envelopes remain usage failures, including a reset event without its producer report.
    /// </summary>
    [Theory]
    [InlineData("standalone-event", Label = "event-without-report")]
    [InlineData("wrong-contract", Label = "json-role-with-tensorpack-contract")]
    [InlineData("wrong-media", Label = "json-role-with-tensorpack-media")]
    [InlineData("missing-target", Label = "deferred-variant-with-invalid-required-roles")]
    public async Task ShouldRetainUsageClassificationWhenDeferredRoleEnvelopeIsMalformed(string mutation)
    {
        // Given: One explicit contract, media, association, or required-role contradiction.
        using OptimizedForwardProcessContext context = new();
        JsonNode role = AddDeferredJsonRole(
            context,
            mutation == "standalone-event" ? "last_reset_event" : "parameter_state_report"
        );
        if (mutation == "wrong-contract")
        {
            role["contract_id"] = "kamerton:tensorpack:1.0";
        }
        else if (mutation == "wrong-media")
        {
            role["media_type"] = "application/vnd.kamerton.tensorpack.v1";
        }
        else if (mutation == "missing-target")
        {
            JsonArray inputs = context.Request["inputs"]!.AsArray();
            inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == "target"));
        }

        // When: The actual executable admits the closed role envelope.
        int exit = await context.Run();

        // Then: It rejects the malformed request without claiming an unimplemented route or publishing outputs.
        Assert.Equal(2, exit);
        RequireReport(context, "usage_or_configuration_error", 2, "invalid_request_or_configuration", null);
        OptimizedForwardFailureTests.RequireNoOutputs(context);
    }

    internal static void RequireReport(
        OptimizedForwardProcessContext context,
        string status,
        int exit,
        string reason,
        string? reachedRoute
    )
    {
        Assert.True(File.Exists(context.ReportPath));
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        JsonElement report = document.RootElement;
        Assert.Equal(ProtocolConstants.ContractId, report.GetProperty("contract_id").GetString());
        Assert.Equal(context.Request["request_id"]!.GetValue<string>(), report.GetProperty("request_id").GetString());
        Assert.Equal(
            ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(context.Request)),
            report.GetProperty("request_sha256").GetString()
        );
        Assert.Equal(context.Request["verb"]!.GetValue<string>(), report.GetProperty("verb").GetString());
        Assert.Equal(status, report.GetProperty("status").GetString());
        Assert.Equal(exit, report.GetProperty("exit_code").GetInt32());
        Assert.Equal(JsonValueKind.Null, report.GetProperty("refusal").ValueKind);
        Assert.Empty(report.GetProperty("outputs").EnumerateArray());
        JsonElement error = report.GetProperty("error");
        Assert.Equal(reason, error.GetProperty("reason_code").GetString());
        Assert.False(string.IsNullOrWhiteSpace(error.GetProperty("message").GetString()));
        Assert.Equal(
            reachedRoute is null ? ["message", "reason_code"] : ["message", "reached_route", "reason_code"],
            error.EnumerateObject().Select(property => property.Name).Order(StringComparer.Ordinal).ToArray()
        );
        if (reachedRoute is not null)
        {
            Assert.Equal(reachedRoute, error.GetProperty("reached_route").GetString());
        }
    }

    private static JsonNode AddDeferredJsonRole(OptimizedForwardProcessContext context, string role)
    {
        // No deferred codec is activated: only the registered role/contract envelope is under test.
        byte[] bytes = "{}"u8.ToArray();
        File.WriteAllBytes(Path.Combine(context.DirectoryPath, role), bytes);
        JsonNode reference = JsonSerializer.SerializeToNode(
            new ArtifactReference(
                role,
                ProtocolConstants.ContractId,
                "application/json",
                role,
                "2",
                Convert.ToHexStringLower(SHA256.HashData(bytes))
            )
        )!;
        context.Request["inputs"]!.AsArray().Add(reference);
        return reference;
    }
}
