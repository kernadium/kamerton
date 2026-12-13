using System;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.TrainStep;
using Kamerton.TensorPack;
using Kamerton.TestSupport.Execution;
using Xunit;

namespace Kamerton.Optimized.Tests.Train;

/// <summary>
/// Actual dotnet_optimized finite train composition and native checkpoint continuation, without activating later-state
/// report adoption.
/// </summary>
public sealed class OptimizedTrainOperationTests
{
    private static readonly float[] LaterTarget = [0.5F, -0.25F, 0.75F, 1.0F];

    /// <summary>Logical phase identity makes one-pair train exactly the final-state subset of train-step.</summary>
    [Theory]
    [MemberData(nameof(ExecutionMatrixData.TrainingRouteCases), MemberType = typeof(ExecutionMatrixData))]
    public async Task ShouldMatchTrainStepWhenOnlyOnePairIsRequested(bool bfloat16, bool hybrid, bool crossEntropy)
    {
        // Given: Identical original source bytes under ordinary and step-prefixed transport roles.
        using OptimizedTrainStepProcessContext step = new(bfloat16, hybrid, crossEntropy);
        using OptimizedTrainProcessContext train = new(bfloat16, hybrid, crossEntropy);

        // When: Both actual apphosts run their corresponding native optimized transaction.
        Assert.Equal(0, await step.Run());
        Assert.Equal(0, await train.Run());

        // Then: All four final state bytes and generations agree while train emits no per-step artifact.
        foreach (string role in StateRoles)
        {
            Assert.Equal(
                File.ReadAllBytes(step.Process.OutputPath(role)),
                File.ReadAllBytes(train.Process.OutputPath(role))
            );
        }

        using JsonDocument stepReport = JsonDocument.Parse(File.ReadAllBytes(step.Process.ReportPath));
        using JsonDocument trainReport = JsonDocument.Parse(File.ReadAllBytes(train.Process.ReportPath));
        JsonElement rows = RequireReport(trainReport.RootElement, 1);
        Assert.Equal(
            stepReport.RootElement.GetProperty("provenance").GetProperty("update_evidence").GetRawText(),
            trainReport.RootElement.GetProperty("provenance").GetProperty("update_evidence").GetRawText()
        );
        Assert.Equal(
            "step_00000000_input",
            rows[0].GetProperty("input_artifact_identity").GetProperty("name").GetString()
        );
        Assert.Equal(
            step.Phase().Input.Sha256,
            rows[0].GetProperty("input_artifact_identity").GetProperty("sha256").GetString()
        );
        Assert.False(File.Exists(train.Process.OutputPath("gradient_snapshot")));
        Assert.False(File.Exists(train.Process.OutputPath("backward_output")));
    }

    /// <summary>
    /// Numeric ordinal order survives reverse physical transport and exact native checkpoint interruption/resumption.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-adam")]
    [InlineData(true, false, Label = "bf16-adam")]
    [InlineData(false, true, Label = "fp32-q8")]
    [InlineData(true, true, Label = "bf16-q8")]
    public async Task ShouldMatchResumedNativeTransactionsWhenReferencesAreReversed(bool bfloat16, bool hybrid)
    {
        // Given: A distinct second target and reversed input-reference array, retaining canonical ordinal names.
        using OptimizedTrainProcessContext context = new(bfloat16, hybrid, count: 2);
        context.SetTarget(1, LaterTarget);
        context.Process.Request["inputs"] = new JsonArray([
            .. context.Process.Request["inputs"]!.AsArray().Reverse().Select(input => input!.DeepClone()),
        ]);

        // When: The real train process consumes the admitted sequence.
        NativeProcessRunResult run = await OptimizedOperationTestAssertions.RunProcessAsync(
            context.Process,
            context.Run
        );

        // Then: Exact state, inline stored losses, phase authority and generation joins equal native continuation.
        OptimizedOperationTestAssertions.RequireNativeProcessRun(
            run,
            bfloat16 ? () => RequireNative<BFloat16>(context) : () => RequireNative<float>(context)
        );
    }

    /// <summary>
    /// Byte-identical frozen parameters still receive two distinct committed transaction generations.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "adam")]
    [InlineData(true, Label = "q8")]
    public async Task ShouldAdvanceEveryReceiptWhenAllTrainCohortsAreFrozen(bool hybrid)
    {
        // Given: Two fully frozen initial-state steps.
        using OptimizedTrainProcessContext context = new(hybrid: hybrid, count: 2);
        context.Step.FreezeAll(true);

        // When: Both native optimizer transactions commit privately before final publication.
        Assert.Equal(0, await context.Run());

        // Then: Parameter/moment/ledger bytes remain exact while each generation and the global update count advance.
        foreach (string role in new[] { "parameters", "neuron_reset_ledger" })
        {
            Assert.Equal(
                File.ReadAllBytes(Path.Combine(context.Process.DirectoryPath, role)),
                File.ReadAllBytes(context.Process.OutputPath("next_" + role))
            );
        }

        RequireFrozenRecords(context);

        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        _ = RequireReport(report.RootElement, 2);
    }

    internal static readonly string[] StateRoles =
    [
        "next_parameters",
        "next_optimizer_state",
        "next_optimizer_state_tensorpack",
        "next_neuron_reset_ledger",
    ];

    private static void RequireFrozenRecords(OptimizedTrainProcessContext context)
    {
        byte[] initial = File.ReadAllBytes(Path.Combine(context.Process.DirectoryPath, "optimizer_state_tensorpack"));
        byte[] final = File.ReadAllBytes(context.Process.OutputPath("next_optimizer_state_tensorpack"));
        TensorPackResourceBudget budget = OptimizerStateResourceBudget.Derive(
            ParameterShapePlan.Create(context.Step.Model),
            context.Step.Optimizer.OptimizerVariant
        );
        TensorPackRecord[] before = TensorPackCodec.ReadTensorPack(
            initial,
            TensorPackCodec.HashTensorPack(initial),
            budget
        );
        TensorPackRecord[] after = TensorPackCodec.ReadTensorPack(final, TensorPackCodec.HashTensorPack(final), budget);
        Assert.Equal(before.Select(record => record.Name), after.Select(record => record.Name));
        foreach ((TensorPackRecord left, TensorPackRecord right) in before.Zip(after))
        {
            if (left.Name == "optimizer_state.update_count")
            {
                Assert.Equal(0UL, System.Buffers.Binary.BinaryPrimitives.ReadUInt64LittleEndian(left.Payload));
                Assert.Equal(2UL, System.Buffers.Binary.BinaryPrimitives.ReadUInt64LittleEndian(right.Payload));
            }
            else
            {
                Assert.Equal(left.Payload.ToArray(), right.Payload.ToArray());
            }
        }
    }

    private static void RequireNative<TStorage>(OptimizedTrainProcessContext context)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedTrainingState<TStorage> owner = context.Step.NativeOwner<TStorage>();
        OptimizedTrainingStepResult<TStorage> first = owner.TrainStep(
            context.Step.Configuration.WorkloadConfiguration!,
            context.Step.Input<TStorage>(),
            context.Step.Target<TStorage>(),
            "first-native",
            ReadFreeze(context),
            context.Phase(0)
        );
        using OptimizedExecutionCheckpoint interrupted = owner.DumpCheckpoint();
        OptimizedTrainingState<TStorage> resumed = OptimizedExecutionTestContext.Owner(
            OptimizedExecutionPublicConsumer.Resume<TStorage>(
                interrupted,
                context.Step.Model,
                context.Process.Execution,
                context.Step.Optimizer
            )
        );
        TensorViewBinding target = OptimizedExecutionTestContext.View<TStorage>(LaterTarget, 2, 2);
        OptimizedTrainingStepResult<TStorage> second = owner.TrainStep(
            context.Step.Configuration.WorkloadConfiguration!,
            context.Step.Input<TStorage>(),
            target,
            "second-native",
            ReadFreeze(context),
            context.Phase(1)
        );
        _ = resumed.TrainStep(
            context.Step.Configuration.WorkloadConfiguration!,
            context.Step.Input<TStorage>(),
            target,
            "resumed-native",
            ReadFreeze(context),
            context.Phase(1)
        );
        using OptimizedExecutionCheckpoint complete = owner.DumpCheckpoint();
        using OptimizedExecutionCheckpoint continued = resumed.DumpCheckpoint();
        Func<Stream>[] sources =
        [
            complete.OpenParameters,
            complete.OpenOptimizerDescriptor,
            complete.OpenOptimizerState,
            complete.OpenGenerationLedger,
        ];
        Func<Stream>[] resumeSources =
        [
            continued.OpenParameters,
            continued.OpenOptimizerDescriptor,
            continued.OpenOptimizerState,
            continued.OpenGenerationLedger,
        ];
        for (int index = 0; index < StateRoles.Length; index++)
        {
            byte[] expected = PersistedExecutionInputs.ReadMember(sources[index]);
            Assert.Equal(expected, PersistedExecutionInputs.ReadMember(resumeSources[index]));
            Assert.Equal(expected, File.ReadAllBytes(context.Process.OutputPath(StateRoles[index])));
        }

        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        JsonElement rows = RequireReport(report.RootElement, 2);
        Assert.Equal(first.Backward.Loss.Values[0], rows[0].GetProperty("loss").GetSingle());
        Assert.Equal(second.Backward.Loss.Values[0], rows[1].GetProperty("loss").GetSingle());
        Assert.Equal((double)first.Backward.Loss.Values[0], rows[0].GetProperty("loss").GetDouble());
        Assert.Equal((double)second.Backward.Loss.Values[0], rows[1].GetProperty("loss").GetDouble());
        Assert.NotEqual(first.Backward.Loss.Values[0], second.Backward.Loss.Values[0]);
    }

    private static Kamerton.Optimized.Optimizer.FreezeSelection ReadFreeze(OptimizedTrainProcessContext context)
    {
        return OptimizedTrainingInputs.ReadFreeze(
            Path.Combine(context.Process.DirectoryPath, "request.json"),
            context.Phase(0).Freeze,
            ParameterShapePlan.Create(context.Step.Model)
        );
    }

    internal static JsonElement RequireReport(JsonElement report, int count)
    {
        Assert.Equal("success", report.GetProperty("status").GetString());
        Assert.Equal(4, report.GetProperty("outputs").GetArrayLength());
        JsonElement provenance = report.GetProperty("provenance");
        Assert.Empty(provenance.GetProperty("snapshots").EnumerateArray());
        JsonElement update = provenance.GetProperty("update_evidence");
        Assert.Equal("0", update.GetProperty("before").GetProperty("update_count").GetString());
        Assert.Equal(
            count.ToString(System.Globalization.CultureInfo.InvariantCulture),
            update.GetProperty("after").GetProperty("update_count").GetString()
        );
        JsonElement rows = provenance.GetProperty("train_steps");
        Assert.Equal(count, rows.GetArrayLength());
        string incoming = update.GetProperty("before").GetProperty("parameter_generation_id").GetString()!;
        for (int index = 0; index < count; index++)
        {
            Assert.Equal(6, rows[index].EnumerateObject().Count());
            Assert.Equal(
                index.ToString("D8", System.Globalization.CultureInfo.InvariantCulture),
                rows[index].GetProperty("step_ordinal").GetString()
            );
            Assert.Equal(incoming, rows[index].GetProperty("incoming_parameter_generation_id").GetString());
            string outgoing = rows[index].GetProperty("outgoing_parameter_generation_id").GetString()!;
            Assert.NotEqual(incoming, outgoing);
            incoming = outgoing;
        }

        Assert.Equal(incoming, update.GetProperty("after").GetProperty("parameter_generation_id").GetString());
        return rows;
    }
}
