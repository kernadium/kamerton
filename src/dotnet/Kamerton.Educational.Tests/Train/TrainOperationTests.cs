using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Reset;
using Kamerton.Educational.Tests.TrainStep;
using Kamerton.SnapshotArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.Train;

/// <summary>Current-contract executable sequence equivalence; no tolerance or independent-accuracy claim.</summary>
public sealed class TrainOperationTests
{
    private static readonly float[] LaterTarget = [0.5F, -0.25F, 0.75F, 1.0F];

    /// <summary>A one-step train exposes only the identical final-state subset of ordinary train-step.</summary>
    [Theory]
    [InlineData(false, false, false, Label = "fp32-adamw32-mse")]
    [InlineData(true, false, false, Label = "bf16-adamw32-mse")]
    [InlineData(false, true, false, Label = "fp32-q8-mse")]
    [InlineData(true, true, false, Label = "bf16-q8-mse")]
    [InlineData(false, false, true, Label = "fp32-adamw32-cross-entropy")]
    [InlineData(true, false, true, Label = "bf16-adamw32-cross-entropy")]
    public async Task ShouldMatchTrainStepWhenSequenceContainsOnePair(bool bfloat16, bool hybrid, bool crossEntropy)
    {
        // Given: Identical initialization, batch and freeze bytes for the two ordinary verbs.
        using ApplyOptimizerTestContext source = new(bfloat16, hybrid);
        if (crossEntropy)
        {
            source.Backward.Request["configuration"]!["workload_configuration"]!["loss_identity"] =
                "softmax_cross_entropy";
            source.Apply.Request["configuration"]!["workload_configuration"]!["loss_identity"] =
                "softmax_cross_entropy";
            source.Backward.WritePack(
                "target",
                [new("target", ElementDType.Unsigned32, [2], new byte[2 * sizeof(uint)])]
            );
        }

        using TrainStepOperationTestContext step = new(source);
        using TrainOperationTestContext train = new(source);

        // When: Both real executables perform exactly one native graph/backward/update.
        BackwardCacheTestContext.RequireSuccess(step.Context, await step.Run());
        BackwardCacheTestContext.RequireSuccess(train.Context, await train.Run());

        // Then: All four state bytes match and the inline loss equals the actual stored train-step FP32 loss.
        RequireStateEquality(step.Context, train.Context);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(train.Context.ReportPath));
        JsonElement evidence = RequireTrainReport(report.RootElement, "0", "1", 1);
        Assert.Equal(
            (double)TrainOperationTestContext.ReadLoss(step.Context),
            evidence[0].GetProperty("loss").GetDouble()
        );
        Assert.False(File.Exists(train.Context.OutputPath("gradient_snapshot")));
        Assert.False(File.Exists(train.Context.OutputPath("backward_output")));
    }

    /// <summary>Physical JSON order does not change ordinal execution or exact continuation state.</summary>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public async Task ShouldFollowOrdinalOrderWhenInputReferencesAreReversed(bool bfloat16)
    {
        // Given: Distinct first/second targets, but a reverse-ordered train reference array.
        using ApplyOptimizerTestContext source = new(bfloat16);
        using TrainStepOperationTestContext first = new(source);
        using TrainStepOperationTestContext next = new(source);
        using TrainOperationTestContext train = new(source, 2);
        train.SetTarget(1, LaterTarget);
        next.Context.WritePack("target", [ForwardOperationTestContext.Floating("target", [2, 2], LaterTarget)]);
        train.Context.Request["inputs"] = new JsonArray([
            .. train.Context.Request["inputs"]!.AsArray().Reverse().Select(input => input!.DeepClone()),
        ]);

        // When: A single train and two separate state-continuing train-step commands execute.
        BackwardCacheTestContext.RequireSuccess(train.Context, await train.Run());
        BackwardCacheTestContext.RequireSuccess(first.Context, await first.Run());
        next.ContinueFrom(first.Context);
        BackwardCacheTestContext.RequireSuccess(next.Context, await next.Run());

        // Then: Final state and each step's actual loss agree with numeric ordinal order, not array order.
        RequireStateEquality(next.Context, train.Context);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(train.Context.ReportPath));
        JsonElement evidence = RequireTrainReport(report.RootElement, "0", "2", 2);
        Assert.Equal(
            (double)TrainOperationTestContext.ReadLoss(first.Context),
            evidence[0].GetProperty("loss").GetDouble()
        );
        Assert.Equal(
            (double)TrainOperationTestContext.ReadLoss(next.Context),
            evidence[1].GetProperty("loss").GetDouble()
        );
    }

    /// <summary>
    /// Actual train reports authorize later train state even when all frozen parameters retain their bits.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "adamw32")]
    [InlineData(true, Label = "q8")]
    public async Task ShouldPreserveFrozenResetHistoryWhenTrainContinuesFromItsActualProducer(bool hybrid)
    {
        // Given: A real reset and a request-local freeze over every cohort.
        using ApplyOptimizerTestContext source = new(hybrid: hybrid);
        using ResetOperationTestContext reset = new(source);
        BackwardCacheTestContext.RequireSuccess(reset.Context, await reset.Run());
        source.ContinueFromReset(reset.Context);
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(ParameterShapePlan.Create(source.Model));
        source.WriteFreeze([
            .. Enumerable
                .Range(0, checked((int)layout.CohortCount))
                .Select(value => value.ToString(CultureInfo.InvariantCulture)),
        ]);
        using TrainOperationTestContext first = new(source, 2);
        using TrainOperationTestContext next = new(source, 1);

        // When: A subsequent train consumes the first train's four actual state artifacts and report.
        BackwardCacheTestContext.RequireSuccess(first.Context, await first.Run());
        next.ContinueFrom(first.Context);
        BackwardCacheTestContext.RequireSuccess(next.Context, await next.Run());

        // Then: Three optimizer receipts advance freshness without changing parameters or replaying reset lineage.
        Assert.Equal(
            File.ReadAllBytes(Path.Combine(first.Context.DirectoryPath, "parameters")),
            File.ReadAllBytes(next.Context.OutputPath("next_parameters"))
        );
        Assert.Equal(
            File.ReadAllBytes(Path.Combine(first.Context.DirectoryPath, "neuron_reset_ledger")),
            File.ReadAllBytes(next.Context.OutputPath("next_neuron_reset_ledger"))
        );
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(next.Context.ReportPath));
        _ = RequireTrainReport(report.RootElement, "2", "3", 1);
        Assert.False(File.Exists(next.Context.OutputPath("neuron_reset_event")));
    }

    internal static void RequireStateEquality(ForwardOperationTestContext expected, ForwardOperationTestContext actual)
    {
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
            Assert.Equal(File.ReadAllBytes(expected.OutputPath(role)), File.ReadAllBytes(actual.OutputPath(role)));
        }
    }

    internal static JsonElement RequireTrainReport(JsonElement report, string beforeCount, string afterCount, int count)
    {
        Assert.Equal(4, report.GetProperty("outputs").GetArrayLength());
        JsonElement provenance = report.GetProperty("provenance");
        Assert.Empty(provenance.GetProperty("snapshots").EnumerateArray());
        JsonElement evidence = provenance.GetProperty("update_evidence");
        Assert.Equal(beforeCount, evidence.GetProperty("before").GetProperty("update_count").GetString());
        Assert.Equal(afterCount, evidence.GetProperty("after").GetProperty("update_count").GetString());
        JsonElement steps = provenance.GetProperty("train_steps");
        Assert.Equal(count, steps.GetArrayLength());
        string? prior = evidence.GetProperty("before").GetProperty("parameter_generation_id").GetString();
        for (int ordinal = 0; ordinal < count; ordinal++)
        {
            JsonElement step = steps[ordinal];
            Assert.Equal(6, step.EnumerateObject().Count());
            Assert.Equal(
                ordinal.ToString("D8", CultureInfo.InvariantCulture),
                step.GetProperty("step_ordinal").GetString()
            );
            Assert.Equal(prior, step.GetProperty("incoming_parameter_generation_id").GetString());
            Assert.NotEqual(prior, step.GetProperty("outgoing_parameter_generation_id").GetString());
            prior = step.GetProperty("outgoing_parameter_generation_id").GetString();
            foreach (string role in new[] { "input", "target" })
            {
                ArtifactReference reference = report
                    .GetProperty("inputs")
                    .EnumerateArray()
                    .Single(input =>
                        input.GetProperty("name").GetString() == TrainOperationTestContext.Role(ordinal, role)
                    )
                    .Deserialize<ArtifactReference>()!;
                SnapshotJson.RequireEqual(
                    GraphSnapshotBinding.ContentIdentity(reference),
                    step.GetProperty(role + "_artifact_identity"),
                    role
                );
            }
        }

        Assert.Equal(prior, evidence.GetProperty("after").GetProperty("parameter_generation_id").GetString());
        Assert.Equal(prior, StateProducerReport.UpdatedGeneration(report.Deserialize<EngineReport>()!).Value);
        return steps;
    }
}
