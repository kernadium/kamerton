using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Optimized.Tests.Forward;

/// <summary>
/// Actual forward process negatives preserve source bytes and never publish partial success artifacts.
/// </summary>
public sealed class OptimizedForwardFailureTests
{
    /// <summary>
    /// Closed source/configuration roles and complete TensorPack authentication precede numerical adoption.
    /// </summary>
    [Theory]
    [InlineData("missing-target", 2, Label = "target-loss-pair")]
    [InlineData("missing-loss", 2, Label = "loss-target-pair")]
    [InlineData("null-loss", 2, Label = "target-without-loss-identity")]
    [InlineData("null-workload", 2, Label = "missing-workload")]
    [InlineData("configured-route", 2, Label = "configuration-route-mismatch")]
    [InlineData("misplaced-seed", 2, Label = "misplaced-model-field")]
    [InlineData("cache-output", 1, Label = "cache-without-source-context")]
    [InlineData("cache-input", 2, Label = "no-stale-cache-adoption")]
    [InlineData("state-report", 2, Label = "state-report-is-not-tensorpack")]
    [InlineData("artifact-contract", 2, Label = "wrong-artifact-contract")]
    [InlineData("input-shape", 2, Label = "input-shape-mismatch")]
    [InlineData("input-dtype", 2, Label = "input-source-must-be-fp32")]
    [InlineData("parameter-inventory", 2, Label = "incomplete-parameter-pack")]
    [InlineData("source-digest", 4, Label = "stale-input-digest")]
    [InlineData("authenticated-malformed", 4, Label = "malformed-authenticated-pack")]
    [InlineData("input-nonfinite", 3, Label = "nonfinite-source")]
    [InlineData("loss-overflow", 3, Label = "nonfinite-derived-loss")]
    public async Task ShouldPublishNoOutputWhenSourceOrRequestIsInvalid(string mutation, int expectedExit)
    {
        // Given: One explicit invalid artifact or role/configuration contradiction in a real forward request.
        using OptimizedForwardProcessContext context = new();
        Mutate(context, mutation);
        Dictionary<string, byte[]> before = context.InputBytes();

        // When: The actual dotnet_optimized executable authenticates, admits and evaluates only the allowed request.
        int exit = await context.Run(
            environment: mutation == "cache-output"
                ? new Dictionary<string, string?> { ["KAMERTON_SOURCE_COMMIT"] = null, ["KAMERTON_SOURCE_TREE"] = null }
                : null
        );

        // Then: The exact failure classification leaves every source and final destination untouched.
        Assert.Equal(expectedExit, exit);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        RequireNoOutputs(context);
    }

    /// <summary>Class indices are checked before indexed access and are not inferred from floating targets.</summary>
    [Fact]
    public async Task ShouldRejectTargetWhenClassIndexExceedsOutputWidth()
    {
        // Given: A cross-entropy target containing an index equal to the output width.
        using OptimizedForwardProcessContext context = new(loss: "softmax_cross_entropy");
        context.WritePack("target", [OptimizedForwardProcessContext.Classes([2U, 0U])]);

        // When: The actual process admits the authenticated target.
        int exit = await context.Run();

        // Then: Typed usage occurs before graph/loss output publication.
        Assert.Equal(2, exit);
        RequireNoOutputs(context);
    }

    /// <summary>
    /// A well-formed TensorPack is not an admitted input unless its complete record inventory is exact.
    /// </summary>
    [Theory]
    [InlineData(false, 2, Label = "missing-named-input")]
    [InlineData(true, 4, Label = "extra-record")]
    public async Task ShouldRejectPackWhenNamedInputInventoryIsWrong(bool extra, int expectedExit)
    {
        // Given: An authenticated pack with either a different record or an additional record.
        using OptimizedForwardProcessContext context = new();
        TensorPackRecord unexpected = OptimizedForwardProcessContext.Floating("other", [2, 2], [0F, 0F, 0F, 0F]);
        context.WritePack(
            "input",
            extra
                ? [OptimizedForwardProcessContext.Floating("input", [2, 2], [0F, 0F, 0F, 0F]), unexpected]
                : [unexpected]
        );

        // When: The real process authenticates the complete input pack against its derived one-record budget.
        int exit = await context.Run();

        // Then: Authenticated wrong names are usage errors; the existing extra-count budget refusal remains an artifact
        // error.
        Assert.Equal(expectedExit, exit);
        RequireNoOutputs(context);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        Assert.Equal(expectedExit, report.RootElement.GetProperty("exit_code").GetInt32());
    }

    /// <summary>
    /// Authenticated parameter storage retains nonfinite classification on both native storage routes.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public async Task ShouldReportStrictFailureWhenAuthenticatedParameterIsNonfinite(bool bfloat16)
    {
        // Given: A complete current parameter pack with one nonfinite primary lane and a matching artifact digest.
        using OptimizedForwardProcessContext context = new(bfloat16);
        TensorPackRecord[] records =
        [
            .. OptimizedExecutionTestContext
                .Parameters(context.Model)
                .OrderBy(pair => pair.Key, StringComparer.Ordinal)
                .Select(pair =>
                {
                    float[] values = pair.Value.Values.ToArray();
                    if (pair.Key == "input_projection.weight")
                    {
                        values[0] = float.NaN;
                    }

                    return OptimizedForwardProcessContext.Floating(
                        pair.Key,
                        pair.Value.Shape.Dimensions.ToArray(),
                        values
                    );
                }),
        ];
        context.WritePack("parameters", records);

        // When: The real executable asks the existing engine state decoder for its private parameter registry.
        int exit = await context.Run();

        // Then: nonfinite is distinguished from format corruption and no graph output is published.
        Assert.Equal(3, exit);
        RequireNoOutputs(context);
    }

    /// <summary>The ordinary first compute store may refuse finite FP32 values that overflow BF16.</summary>
    [Fact]
    public async Task ShouldReportStrictFailureWhenFirstBFloat16InputStoreOverflows()
    {
        // Given: Finite source bytes whose first input value is above the finite BF16 rounding range.
        using OptimizedForwardProcessContext context = new(bfloat16: true);
        context.WritePack(
            "input",
            [OptimizedForwardProcessContext.Floating("input", [2, 2], [float.MaxValue, 0F, 0F, 0F])]
        );

        // When: The actual executable uses the existing optimized FP32-to-BF16 store.
        int exit = await context.Run();

        // Then: nonfinite refusal publishes neither prediction nor loss.
        Assert.Equal(3, exit);
        RequireNoOutputs(context);
    }

    /// <summary>
    /// A later create-once conflict rolls back the earlier output, preserving the existing loss bytes.
    /// </summary>
    [Fact]
    public async Task ShouldPreserveExistingLossWhenFinalPublicationConflicts()
    {
        // Given: The second declared output already exists.
        using OptimizedForwardProcessContext context = new();
        byte[] sentinel = [8, 61, 24];
        File.WriteAllBytes(context.OutputPath("loss"), sentinel);

        // When: Both native results are ready but the complete transaction cannot publish.
        int exit = await context.Run();

        // Then: The old loss survives, no output escapes, and the failure report claims no partial result.
        Assert.Equal(4, exit);
        Assert.Equal(sentinel, File.ReadAllBytes(context.OutputPath("loss")));
        RequireNoOutputs(context, "loss");
    }

    private static void Mutate(OptimizedForwardProcessContext context, string mutation)
    {
        JsonArray inputs = context.Request["inputs"]!.AsArray();
        JsonArray outputs = context.Request["expected_outputs"]!.AsArray();
        JsonNode input = inputs.Single(input => input!["name"]!.GetValue<string>() == "input")!;
        switch (mutation)
        {
            case "missing-target":
                inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == "target"));
                break;
            case "missing-loss":
                outputs.Remove(outputs.Single(output => output!["name"]!.GetValue<string>() == "loss"));
                break;
            case "null-loss":
                context.Request["configuration"]!["workload_configuration"]!["loss_identity"] = null;
                break;
            case "null-workload":
                context.Request["configuration"]!["workload_configuration"] = null;
                break;
            case "configured-route":
                context.Request["configuration"]!["execution_configuration"]!["provider_id"] = "foreign_provider";
                break;
            case "misplaced-seed":
                context.Request["configuration"]!["model_configuration"]!["parameter_seed"] = "0x0000000000000123";
                break;
            case "cache-output":
                context.DeclareOutput("activation_cache");
                break;
            case "cache-input":
                AddRole(inputs, input, "activation_cache");
                break;
            case "state-report":
                AddRole(inputs, input, "parameter_state_report");
                break;
            default:
                MutateArtifact(context, input, mutation);
                break;
        }
    }

    private static void MutateArtifact(OptimizedForwardProcessContext context, JsonNode input, string mutation)
    {
        switch (mutation)
        {
            case "artifact-contract":
                input["contract_id"] = "kamerton:tensorpack:2.0";
                break;
            case "input-shape":
                context.WritePack(
                    "input",
                    [OptimizedForwardProcessContext.Floating("input", [1, 4], [1F, 2F, 3F, 4F])]
                );
                break;
            case "input-dtype":
                context.WritePack("input", [new("input", ElementDType.Unsigned32, [2, 2], new byte[16])]);
                break;
            case "parameter-inventory":
                context.WritePack(
                    "parameters",
                    [OptimizedForwardProcessContext.Floating("input_projection.weight", [2, 2], [1F, 2F, 3F, 4F])]
                );
                break;
            case "source-digest":
                input["sha256"] = new string('0', 64);
                break;
            case "authenticated-malformed":
                Corrupt(context, input);
                break;
            case "input-nonfinite":
                context.WritePack(
                    "input",
                    [OptimizedForwardProcessContext.Floating("input", [2, 2], [float.NaN, 0F, 0F, 0F])]
                );
                break;
            case "loss-overflow":
                context.WritePack(
                    "target",
                    [
                        OptimizedForwardProcessContext.Floating(
                            "target",
                            [2, 2],
                            [float.MaxValue, float.MaxValue, float.MaxValue, float.MaxValue]
                        ),
                    ]
                );
                break;
            default:
                throw new ArgumentException("Unknown forward negative fixture.");
        }
    }

    private static void AddRole(JsonArray inputs, JsonNode input, string role)
    {
        JsonNode extra = input.DeepClone();
        extra["name"] = role;
        inputs.Add(extra);
    }

    private static void Corrupt(OptimizedForwardProcessContext context, JsonNode input)
    {
        string path = Path.Combine(context.DirectoryPath, "input");
        byte[] bytes = File.ReadAllBytes(path);
        bytes[0] ^= 0xFF;
        File.WriteAllBytes(path, bytes);
        input["sha256"] = TensorPackCodec.HashTensorPack(bytes);
    }

    internal static void RequireNoOutputs(OptimizedForwardProcessContext context, string? existing = null)
    {
        foreach (JsonNode? output in context.Request["expected_outputs"]!.AsArray())
        {
            string name = output!["name"]!.GetValue<string>();
            Assert.Equal(name == existing, File.Exists(context.OutputPath(name)));
        }

        if (File.Exists(context.ReportPath))
        {
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
            Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        }
    }
}
