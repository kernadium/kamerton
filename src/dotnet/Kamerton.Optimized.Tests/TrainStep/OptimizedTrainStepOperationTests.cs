using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.TensorPack;
using Kamerton.TestSupport.Execution;
using Xunit;

namespace Kamerton.Optimized.Tests.TrainStep;

/// <summary>
/// Actual dotnet_optimized executable/native composition, exact snapshot provenance and initial state continuation; not
/// tolerance certification.
/// </summary>
public sealed class OptimizedTrainStepOperationTests
{
    /// <summary>
    /// The seven actual outputs match one native optimized step and its complete checkpoint under each admitted
    /// storage/loss/optimizer route.
    /// </summary>
    [Theory]
    [MemberData(nameof(ExecutionMatrixData.TrainingRouteCases), MemberType = typeof(ExecutionMatrixData))]
    public async Task ShouldMatchOneNativeStepWhenExecutablePublishesCompleteTraining(
        bool bfloat16,
        bool hybrid,
        bool crossEntropy
    )
    {
        // Given: Real initialization and authenticated ordinary batch/freeze sources, including actual q8-sized
        // matrices.
        using OptimizedTrainStepProcessContext context = new(bfloat16, hybrid, crossEntropy);
        Dictionary<string, byte[]> before = context.Process.InputBytes();

        // When: The built apphost runs one complete optimized step.
        int exit = await context.Run();

        // Then: Every graph/state byte and the incoming gradient authority match existing native composition exactly.
        Assert.Equal(0, exit);
        if (bfloat16)
        {
            RequireNative<BFloat16>(context);
        }
        else
        {
            RequireNative<float>(context);
        }

        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
    }

    /// <summary>
    /// Original FP32 source identity survives BF16 rounding even when gradients and frozen parameter results are
    /// identical.
    /// </summary>
    [Fact]
    public async Task ShouldSeparateTransactionsWhenDifferentOriginalSourcesRoundToIdenticalGradients()
    {
        // Given: Two original input packs differing by one FP32 ulp, with identical BF16 storage and fully frozen
        // cohorts.
        using OptimizedTrainStepProcessContext first = new(bfloat16: true);
        using OptimizedTrainStepProcessContext second = new(bfloat16: true);
        using OptimizedTrainStepProcessContext replay = new(bfloat16: true);
        first.FreezeAll(true);
        second.FreezeAll(true);
        replay.FreezeAll(true);
        second.InputValues[0] = float.BitIncrement(second.InputValues[0]);
        second.WriteInput(second.InputValues);
        replay.Request["request_id"] = "relocated-replay";

        // When: Three actual processes execute two source identities and a relocated identical replay.
        Assert.Equal(0, await first.Run());
        Assert.Equal(0, await second.Run());
        Assert.Equal(0, await replay.Run());

        // Then: Equal arithmetic cannot erase original source authority; relocation/request-id cannot invent a new
        // generation.
        Assert.NotEqual(first.Phase().Input.Sha256, second.Phase().Input.Sha256);
        foreach (string role in new[] { "gradient_snapshot", "output", "backward_output", "next_parameters" })
        {
            Assert.Equal(
                File.ReadAllBytes(first.Process.OutputPath(role)),
                File.ReadAllBytes(second.Process.OutputPath(role))
            );
            Assert.Equal(
                File.ReadAllBytes(first.Process.OutputPath(role)),
                File.ReadAllBytes(replay.Process.OutputPath(role))
            );
        }

        Assert.NotEqual(AfterGeneration(first), AfterGeneration(second));
        Assert.Equal(AfterGeneration(first), AfterGeneration(replay));
        Assert.Equal(
            File.ReadAllBytes(Path.Combine(first.Process.DirectoryPath, "parameters")),
            File.ReadAllBytes(first.Process.OutputPath("next_parameters"))
        );
    }

    private static void RequireNative<TStorage>(OptimizedTrainStepProcessContext context)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedTrainingState<TStorage> native = context.NativeOwner<TStorage>();
        OptimizedTrainingState<TStorage> split = context.NativeOwner<TStorage>();
        OptimizedTrainingSnapshot<TStorage> before = native.Snapshot;
        OptimizedTrainingStepResult<TStorage> expected = native.TrainStep(
            context.Configuration.WorkloadConfiguration!,
            context.Input<TStorage>(),
            context.Target<TStorage>(),
            "native",
            context.Freeze(),
            context.Phase()
        );
        OptimizedGraphForwardResult<TStorage> forward = split.Snapshot.Engine.Forward(
            context.Configuration.WorkloadConfiguration!,
            context.Input<TStorage>(),
            "split"
        );
        OptimizedGraphBackwardResult<TStorage> backward = split.Snapshot.Engine.Backward(
            context.Configuration.WorkloadConfiguration!,
            forward.ActivationCache,
            context.Target<TStorage>(),
            "split"
        );
        _ = split.ApplyOptimizer(backward.Gradients, context.Freeze(), context.Phase());
        Assert.Equal(
            expected.Snapshot.Parameters.ParameterGenerationId,
            split.Snapshot.Parameters.ParameterGenerationId
        );
        Assert.Equal(
            TensorPackCodec.WriteTensorPack([
                OptimizedTrainStepProcessContext.Record("output", expected.Forward.Output),
            ]),
            File.ReadAllBytes(context.Process.OutputPath("output"))
        );
        Assert.Equal(
            TensorPackCodec.WriteTensorPack([
                OptimizedTrainStepProcessContext.Record("input_gradient", expected.Backward.InputGradient),
                OptimizedTrainStepProcessContext.Record("loss", expected.Backward.Loss),
            ]),
            File.ReadAllBytes(context.Process.OutputPath("backward_output"))
        );
        Assert.Equal(
            TensorPackCodec.WriteTensorPack(
                expected.Backward.Gradients.Select(entry =>
                    OptimizedTrainStepProcessContext.Record(entry.Name.CanonicalName, entry.Tensor)
                )
            ),
            File.ReadAllBytes(context.Process.OutputPath("gradient_snapshot"))
        );
        using OptimizedExecutionCheckpoint saved = native.DumpCheckpoint();
        using OptimizedExecutionCheckpoint isolated = split.DumpCheckpoint();
        foreach (
            (string role, Func<Stream> read, Func<Stream> splitRead) in new (string, Func<Stream>, Func<Stream>)[]
            {
                ("next_parameters", saved.OpenParameters, isolated.OpenParameters),
                ("next_optimizer_state", saved.OpenOptimizerDescriptor, isolated.OpenOptimizerDescriptor),
                ("next_optimizer_state_tensorpack", saved.OpenOptimizerState, isolated.OpenOptimizerState),
                ("next_neuron_reset_ledger", saved.OpenGenerationLedger, isolated.OpenGenerationLedger),
            }
        )
        {
            byte[] bytes = PersistedExecutionInputs.ReadMember(read);
            Assert.Equal(bytes, File.ReadAllBytes(context.Process.OutputPath(role)));
            Assert.Equal(bytes, PersistedExecutionInputs.ReadMember(splitRead));
        }

        RequireReport(
            context,
            before.Parameters.ParameterGenerationId.Value,
            expected.Snapshot.Parameters.ParameterGenerationId.Value
        );
    }

    private static void RequireReport(OptimizedTrainStepProcessContext context, string before, string after)
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        JsonElement report = document.RootElement;
        Assert.Equal("success", report.GetProperty("status").GetString());
        Assert.Equal(0, report.GetProperty("exit_code").GetInt32());
        Assert.Equal(7, report.GetProperty("outputs").GetArrayLength());
        JsonElement provenance = report.GetProperty("provenance");
        JsonElement update = provenance.GetProperty("update_evidence");
        Assert.Equal(before, update.GetProperty("before").GetProperty("parameter_generation_id").GetString());
        Assert.Equal(after, update.GetProperty("after").GetProperty("parameter_generation_id").GetString());
        Assert.Equal("1", update.GetProperty("after").GetProperty("update_count").GetString());
        JsonElement snapshot = Assert.Single(provenance.GetProperty("snapshots").EnumerateArray());
        Assert.Equal(before, snapshot.GetProperty("parameter_generation_id").GetString());
        OptimizedOperationTestAssertions.RequireSnapshotProducerAndInputs(
            snapshot,
            context.Phase().Input.Sha256,
            context.Phase().Target.Sha256
        );
        OptimizedOperationTestAssertions.RequireReportOutputs(report, context.Process.OutputPath);
    }

    private static string AfterGeneration(OptimizedTrainStepProcessContext context)
    {
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        return report
            .RootElement.GetProperty("provenance")
            .GetProperty("update_evidence")
            .GetProperty("after")
            .GetProperty("parameter_generation_id")
            .GetString()!;
    }
}
