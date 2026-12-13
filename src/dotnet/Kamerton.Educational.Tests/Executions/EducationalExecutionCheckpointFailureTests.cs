using System;
using System.Collections.Generic;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Training;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;
using static Kamerton.Educational.Tests.TrainingState.TrainingStateCheckpointTestData;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>
/// Authentication and compute-admission failures preserve complete native state and reusable handles.
/// </summary>
public sealed class EducationalExecutionCheckpointFailureTests : ExecutionCheckpointFailureSuite
{
    internal override CorruptedCheckpointScenario OpenCorruptedCheckpointScenario()
    {
        EducationalExecution native = Training(bfloat16: true);
        _ = native.TrainStep(Workload(false), Input(), Target(false), "warmup");
        return WithCleanupOnFailure(native.DumpState(), checkpoint =>
        {
            EducationalTrainingSnapshot before = Owner(native).Snapshot;
            EducationalExecutionBackwardResult gradients = native.Backward(
                Workload(false),
                RetainedForward(native, "gradients"),
                Target(false),
                "gradients"
            );
            EducationalExecutionForwardResult cache = RetainedForward(native, "retained");
            return new CorruptedCheckpointScenario(
                checkpoint.OpenParameters,
                checkpoint.OpenOptimizerState,
                checkpoint.OpenGenerationLedger,
                () => _ = native.LoadState(checkpoint),
                () =>
                {
                    Assert.Same(before, Owner(native).Snapshot);
                    Assert.NotNull(native.Backward(Workload(false), cache, Target(false), "retained"));
                    Assert.Equal(2UL, native.ApplyOptimizer(gradients).UpdateCount);
                },
                () => native.LoadState(checkpoint).UpdateCount,
                checkpoint
            );
        });
    }

    internal override ConfigurationMismatchScenario OpenConfigurationMismatchScenario(bool optimizerMismatch)
    {
        EducationalExecution source = Training();
        return WithCleanupOnFailure(source.DumpState(), checkpoint =>
        {
            EducationalExecution destination = InitializedTraining(
                Model(),
                Execution(false),
                EducationalExecutionTestContext.Optimizer(optimizerMismatch),
                parameterSeed: optimizerMismatch ? 0x123UL : 0x124UL
            );
            EducationalTrainingSnapshot before = Owner(destination).Snapshot;
            EducationalExecutionForwardResult cache = RetainedForward(destination, "retained");
            return new ConfigurationMismatchScenario(
                () => destination.LoadState(checkpoint).UpdateCount,
                () =>
                {
                    Assert.Same(before, Owner(destination).Snapshot);
                    Assert.NotNull(destination.Backward(Workload(false), cache, Target(false), "retained"));
                },
                () => source.InitializationRecord,
                () => destination.InitializationRecord,
                before.InitializationRecord.ParameterSeed,
                () => source.LoadState(checkpoint).UpdateCount,
                checkpoint
            );
        });
    }

    internal override ComputeOverflowScenario OpenComputeOverflowScenario()
    {
        EducationalExecution native = Training(bfloat16: true);
        EducationalTrainingSnapshot before = Owner(native).Snapshot;
        Dictionary<string, TensorView> supplied = new(native.Snapshot.Parameters, StringComparer.Ordinal)
        {
            ["output_projection.bias"] = Values([float.MaxValue, 0.0F], 2),
        };
        EducationalTrainingState source = State(
            EducationalExecutionTestContext.Configuration(Model(), EducationalExecutionTestContext.Optimizer(), true),
            ParameterRegistry.Capture(Model(), supplied)
        );
        return WithCleanupOnFailure(source.DumpCheckpoint(), checkpoint =>
        {
            EducationalExecutionForwardResult cache = RetainedForward(native, "retained");
            return new ComputeOverflowScenario(
                () => _ = native.LoadState(checkpoint),
                act => Assert.Throws<NonFiniteException>(act),
                () =>
                {
                    Assert.Same(before, Owner(native).Snapshot);
                    Assert.NotNull(native.Backward(Workload(false), cache, Target(false), "retained"));
                },
                checkpoint.ParameterByteCount,
                checkpoint.OpenParameters,
                checkpoint
            );
        });
    }

    internal override MissingTrainingStateScenario OpenMissingTrainingStateScenario()
    {
        EducationalExecution graph = InitializedGraph(Model(), Execution(false));
        EducationalExecution native = Training();
        EducationalExecutionCheckpoint checkpoint = native.DumpState();
        EducationalTrainingSnapshot before = Owner(native).Snapshot;
        return new MissingTrainingStateScenario(
            () => _ = graph.DumpState(),
            () => _ = graph.LoadState(checkpoint),
            () => _ = native.LoadState(null!),
            () =>
            {
                Assert.Same(before, Owner(native).Snapshot);
                Assert.NotNull(graph.Predict(PredictionWorkload(), Input(), "after-refusal"));
            },
            checkpoint
        );
    }

    private static EducationalExecutionForwardResult RetainedForward(EducationalExecution owner, string tag)
    {
        return owner.Forward(Workload(false), Input(), tag, Target(false), retainActivationCache: true);
    }
}
