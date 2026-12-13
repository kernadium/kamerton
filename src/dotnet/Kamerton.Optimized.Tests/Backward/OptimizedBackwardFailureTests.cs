using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Optimized.Tests.Backward;

/// <summary>Actual ordinary backward failures preserve caller sources and never publish private gradients.</summary>
public sealed class OptimizedBackwardFailureTests
{
    /// <summary>Semantic refusals remain distinct from authenticated format failure and nonfinite execution.</summary>
    [Theory]
    [InlineData("missing-target", 2, Label = "missing-target")]
    [InlineData("missing-gradient", 2, Label = "missing-gradient-output")]
    [InlineData("extra-output", 2, Label = "forbidden-forward-output")]
    [InlineData("extra-input", 2, Label = "no-invented-initialization-input")]
    [InlineData("duplicate-input", 2, Label = "duplicate-input")]
    [InlineData("null-loss", 2, Label = "missing-loss-identity")]
    [InlineData("null-workload", 2, Label = "missing-workload")]
    [InlineData("wrong-route", 2, Label = "configured-execution-mismatch")]
    [InlineData("target-shape", 2, Label = "wrong-target-shape")]
    [InlineData("target-dtype", 2, Label = "wrong-mse-target-dtype")]
    [InlineData("parameter-inventory", 2, Label = "canonical-missing-parameter")]
    [InlineData("input-name", 2, Label = "canonical-wrong-input-name")]
    [InlineData("extra-record", 4, Label = "retained-extra-count-budget")]
    [InlineData("wrong-contract", 2, Label = "invalid-artifact-contract")]
    [InlineData("source-digest", 4, Label = "stale-artifact-digest")]
    [InlineData("source-crc", 4, Label = "reauthenticated-corrupt-container")]
    [InlineData("input-nonfinite", 3, Label = "nonfinite-original-input")]
    [InlineData("loss-overflow", 3, Label = "finite-source-loss-overflow")]
    public async Task ShouldPreserveSourcesWhenOrdinaryBackwardCannotCommit(string mutation, int expectedExit)
    {
        // Given: One explicit malformed source or unsupported role/configuration combination.
        using OptimizedBackwardProcessContext context = new();
        Mutate(context, mutation);
        Dictionary<string, byte[]> before = context.Process.InputBytes();

        // When: The real apphost authenticates and attempts its private native graph operation.
        Assert.Equal(expectedExit, await context.Run());

        // Then: Every original source survives; only a typed failure report may publish, never a partial gradient
        // result.
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
        if (mutation != "source-digest")
        {
            RequireFailureReport(context, expectedExit);
        }
    }

    /// <summary>Class indices remain unsigned configured targets and cannot index outside the output.</summary>
    [Fact]
    public async Task ShouldRejectClassTargetWhenAnIndexIsOutOfRange()
    {
        // Given: An authenticated uint32 class index exactly equal to output width.
        using OptimizedBackwardProcessContext context = new(crossEntropy: true);
        context.Process.WritePack("target", [OptimizedForwardProcessContext.Classes([2U, 0U])]);

        // When: Native cross-entropy target validation runs in the actual process.
        Assert.Equal(2, await context.Run());

        // Then: Usage refusal publishes no backwards result and preserves the ordinary failure provenance shape.
        RequireFailureReport(context, 2);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
    }

    /// <summary>A create-once conflict after the first output rolls that output back.</summary>
    [Fact]
    public async Task ShouldKeepExistingGradientWhenLatePublicationConflicts()
    {
        // Given: The second declared destination already contains caller-owned bytes.
        using OptimizedBackwardProcessContext context = new();
        byte[] sentinel = [17, 9, 4];
        File.WriteAllBytes(context.Process.OutputPath("gradient_snapshot"), sentinel);

        // When: The complete private graph reaches final atomic publication.
        Assert.Equal(4, await context.Run());

        // Then: The old destination survives, the earlier result rolls back and no snapshot claims success.
        Assert.Equal(sentinel, File.ReadAllBytes(context.Process.OutputPath("gradient_snapshot")));
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process, "gradient_snapshot");
        RequireFailureReport(context, 4);
    }

    internal static void RequireFailureReport(OptimizedBackwardProcessContext context, int expectedExit)
    {
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        Assert.Equal(expectedExit, report.RootElement.GetProperty("exit_code").GetInt32());
        JsonElement provenance = report.RootElement.GetProperty("provenance");
        Assert.Empty(provenance.GetProperty("snapshots").EnumerateArray());
        Assert.Empty(provenance.GetProperty("train_steps").EnumerateArray());
        Assert.Equal(JsonValueKind.Null, provenance.GetProperty("update_evidence").ValueKind);
    }

    private static void Mutate(OptimizedBackwardProcessContext context, string mutation)
    {
        OptimizedForwardProcessContext process = context.Process;
        JsonArray inputs = process.Request["inputs"]!.AsArray();
        JsonArray outputs = process.Request["expected_outputs"]!.AsArray();
        switch (mutation)
        {
            case "missing-target":
                inputs.Remove(context.Input("target"));
                break;
            case "missing-gradient":
                outputs.Remove(outputs.Single(output => output!["name"]!.GetValue<string>() == "gradient_snapshot"));
                break;
            case "extra-output":
                process.DeclareOutput("output");
                break;
            case "extra-input":
                context.WriteJson("initialization_record", "{}"u8.ToArray());
                context.Input("initialization_record")["contract_id"] = "kamerton:initialization:1.0";
                break;
            case "duplicate-input":
                inputs.Add(context.Input("input").DeepClone());
                break;
            case "null-loss":
                process.Request["configuration"]!["workload_configuration"]!["loss_identity"] = null;
                break;
            case "null-workload":
                process.Request["configuration"]!["workload_configuration"] = null;
                break;
            case "wrong-route":
                process.Request["configuration"]!["execution_configuration"]!["provider_id"] = "foreign";
                break;
            case "wrong-contract":
                context.Input("target")["contract_id"] = "kamerton:tensorpack:2.0";
                break;
            default:
                MutateBytes(context, mutation);
                break;
        }
    }

    private static void MutateBytes(OptimizedBackwardProcessContext context, string mutation)
    {
        OptimizedForwardProcessContext process = context.Process;
        switch (mutation)
        {
            case "source-digest":
                context.Input("input")["sha256"] = new string('0', 64);
                break;
            case "target-shape":
                process.WritePack(
                    "target",
                    [OptimizedForwardProcessContext.Floating("target", [1, 4], [0F, 0F, 0F, 0F])]
                );
                break;
            case "target-dtype":
                process.WritePack("target", [new("target", ElementDType.Unsigned32, [2, 2], new byte[16])]);
                break;
            case "parameter-inventory":
                process.WritePack(
                    "parameters",
                    [OptimizedForwardProcessContext.Floating("input_projection.weight", [2, 2], [1F, 0F, 0F, 1F])]
                );
                break;
            case "input-name":
                process.WritePack(
                    "input",
                    [OptimizedForwardProcessContext.Floating("other", [2, 2], [0F, 0F, 0F, 0F])]
                );
                break;
            case "extra-record":
                process.WritePack(
                    "input",
                    [
                        OptimizedForwardProcessContext.Floating("input", [2, 2], [0F, 0F, 0F, 0F]),
                        OptimizedForwardProcessContext.Floating("other", [2, 2], [0F, 0F, 0F, 0F]),
                    ]
                );
                break;
            case "input-nonfinite":
                process.WritePack(
                    "input",
                    [OptimizedForwardProcessContext.Floating("input", [2, 2], [float.NaN, 0F, 0F, 0F])]
                );
                break;
            case "loss-overflow":
                process.WritePack(
                    "target",
                    [OptimizedForwardProcessContext.Floating("target", [2, 2], [1.0E20F, 1.0E20F, 1.0E20F, 1.0E20F])]
                );
                break;
            case "source-crc":
                string path = Path.Combine(process.DirectoryPath, "input");
                byte[] bytes = File.ReadAllBytes(path);
                bytes[^1] ^= 1;
                File.WriteAllBytes(path, bytes);
                context.Input("input")["sha256"] = TensorPackCodec.HashTensorPack(bytes);
                break;
            default:
                throw new ArgumentException("Unknown backward negative fixture.");
        }
    }
}
