using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.TrainStep;
using Kamerton.TestSupport.Execution;
using Xunit;

namespace Kamerton.Optimized.Tests.ApplyOptimizer;

/// <summary>
/// Existing executable phase composition with exact state bytes and transaction generations, never a tolerance claim.
/// </summary>
public sealed class OptimizedApplyOptimizerOperationTests
{
    /// <summary>
    /// Supplied gradients produce exactly the monolithic transaction for both storage modes, optimizers and losses.
    /// </summary>
    [Theory]
    [MemberData(nameof(ExecutionMatrixData.TrainingRouteCases), MemberType = typeof(ExecutionMatrixData))]
    public async Task ShouldMatchComposedStateWhenApplyingAuthenticatedProducerGradients(
        bool bfloat16,
        bool hybrid,
        bool crossEntropy
    )
    {
        // Given: An actual producer report and its immutable pre-update gradient bytes, with no batch in the consumer.
        using OptimizedApplyOptimizerProcessContext context = new(bfloat16, hybrid, crossEntropy);
        Assert.Equal(0, await context.Produce());
        Dictionary<string, byte[]> before = context.Consumer.Process.InputBytes();
        JsonArray outputs = context.Consumer.Request["expected_outputs"]!.AsArray();
        context.Consumer.Request["expected_outputs"] = new JsonArray([
            .. outputs.Reverse().Select(output => output!.DeepClone()),
        ]);

        // When: A different process executes only the optimizer against the authenticated initial state.
        int exit = await context.Consumer.Run();
        Assert.True(exit == 0, File.ReadAllText(context.Consumer.Process.ReportPath));

        // Then: All four state artifacts, provenance and declaration order agree; original inputs remain untouched.
        RequireEquivalent(context);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        Assert.False(File.Exists(Path.Combine(context.Consumer.Process.DirectoryPath, "input")));
        Assert.False(File.Exists(Path.Combine(context.Consumer.Process.DirectoryPath, "target")));
    }

    /// <summary>
    /// Ordinary backward is accepted independently of train-step, and repeated all-frozen work retains phase-stable
    /// generation.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-frozen")]
    [InlineData(true, Label = "bf16-frozen")]
    public async Task ShouldMatchFrozenCompositionWhenSnapshotComesFromOrdinaryBackward(bool bfloat16)
    {
        // Given: A separate ordinary backward producer and a monolithic control with identical original sources and
        // freeze authority.
        using OptimizedApplyOptimizerProcessContext context = new(bfloat16);
        using OptimizedTrainStepProcessContext control = new(bfloat16);
        context.Consumer.FreezeAll(true);
        control.FreezeAll(true);
        Assert.Equal(0, await context.Produce(backward: true));
        Assert.Equal(0, await control.Run());

        // When: The supplied gradients are applied without running either graph phase.
        Assert.Equal(0, await context.Consumer.Run());

        // Then: Byte-identical parameters still get the same distinct transaction generation as the complete step.
        foreach (
            string role in new[]
            {
                "next_parameters",
                "next_optimizer_state",
                "next_optimizer_state_tensorpack",
                "next_neuron_reset_ledger",
            }
        )
        {
            Assert.Equal(
                File.ReadAllBytes(control.Process.OutputPath(role)),
                File.ReadAllBytes(context.Consumer.Process.OutputPath(role))
            );
        }

        Assert.Equal(
            File.ReadAllBytes(Path.Combine(context.Consumer.Process.DirectoryPath, "parameters")),
            File.ReadAllBytes(context.Consumer.Process.OutputPath("next_parameters"))
        );
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Consumer.Process.ReportPath));
        JsonElement evidence = report.RootElement.GetProperty("provenance").GetProperty("update_evidence");
        Assert.NotEqual(
            evidence.GetProperty("before").GetProperty("parameter_generation_id").GetString(),
            evidence.GetProperty("after").GetProperty("parameter_generation_id").GetString()
        );
    }

    private static void RequireEquivalent(OptimizedApplyOptimizerProcessContext context)
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(context.Consumer.Process.ReportPath));
        JsonElement report = document.RootElement;
        Assert.Equal("success", report.GetProperty("status").GetString());
        string[] declared =
        [
            .. context.Consumer.Request["expected_outputs"]!
                .AsArray()
                .Select(output => output!["name"]!.GetValue<string>()),
        ];
        Assert.Equal(
            declared,
            report.GetProperty("outputs").EnumerateArray().Select(output => output.GetProperty("name").GetString())
        );
        foreach (string role in declared)
        {
            Assert.Equal(
                File.ReadAllBytes(context.Producer.Process.OutputPath(role)),
                File.ReadAllBytes(context.Consumer.Process.OutputPath(role))
            );
        }

        JsonNode provenance = JsonNode.Parse(report.GetProperty("provenance").GetRawText())!;
        Assert.Equal(
            ["selftest", "snapshots", "source_state_configuration_sha256", "train_steps", "update_evidence"],
            provenance.AsObject().Select(pair => pair.Key).Order(StringComparer.Ordinal)
        );
        Assert.Empty(provenance["snapshots"]!.AsArray());
        Assert.Empty(provenance["train_steps"]!.AsArray());
        Assert.Null(provenance["selftest"]);
        Assert.True(
            JsonNode.DeepEquals(context.Report["provenance"]!["update_evidence"], provenance["update_evidence"])
        );
        Assert.Equal(
            context.Report["provenance"]!["source_state_configuration_sha256"]!.GetValue<string>(),
            provenance["source_state_configuration_sha256"]!.GetValue<string>()
        );
    }
}
