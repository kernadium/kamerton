using System.Linq;
using System.Numerics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>
/// Failed checkpoint authentication and compute preparation cannot replace native state or consume read ownership.
/// </summary>
public sealed class OptimizedExecutionCheckpointFailureTests : ExecutionCheckpointFailureSuite
{
    /// <summary>
    /// A private parameter generation cannot become live unless the optimizer descriptor authenticates the same
    /// authority.
    /// </summary>
    [Fact]
    public void ShouldPreserveStateAndCacheWhenPersistedGenerationDisagreesWithOptimizerDescriptor()
    {
        // Given: Exact member bytes with a deliberately mismatched private parameter generation.
        OptimizedExecution<float> native = Training<float>();
        OptimizedTrainingSnapshot<float> before = Owner(native).Snapshot;
        using OptimizedExecutionCheckpoint checkpoint = OptimizedCheckpointMembers.Dump(
            OptimizedExecutionCheckpointTests.Configuration(native),
            before.Parameters,
            before.OptimizerState,
            before.GenerationLedger,
            before.InitializationRecord,
            null,
            wrongGeneration: true
        );
        TensorViewBinding input = View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        OptimizedExecutionForwardResult<float> cache = native.Forward(
            Workload(input),
            input,
            "retained",
            Target<float>(false),
            retainActivationCache: true
        );

        // When: Loading authenticates parameters but cannot join their generation to the optimizer descriptor.
        Assert.Throws<OptimizerException>(() => native.LoadState(checkpoint));

        // Then: The complete old snapshot and usable cache survive the staged refusal.
        Assert.Same(before, Owner(native).Snapshot);
        Assert.NotNull(native.Backward(Workload(input), cache, Target<float>(false), "retained"));
        Assert.Equal(0UL, native.Snapshot.UpdateCount);
    }

    /// <summary>
    /// Live state compatibility excludes compute dtype so an FP32 destination can adopt a BF16 checkpoint.
    /// </summary>
    [Fact]
    public void ShouldLoadBFloat16CheckpointIntoFloat32DestinationWhenComputeDtypeDiffers()
    {
        // Given: A BF16 checkpoint and a same-shape FP32 destination.
        OptimizedExecution<BFloat16> source = Training<BFloat16>();
        using OptimizedExecutionCheckpoint checkpoint = source.DumpState();
        OptimizedExecution<float> destination = Training<float>();

        // When: The FP32 owner loads the BF16 checkpoint.
        ulong? loadedUpdateCount = destination.LoadState(checkpoint).UpdateCount;

        // Then: The destination adopts the source initialization record and the source can still reload.
        Assert.Equal(0UL, loadedUpdateCount);
        Assert.Equal(source.InitializationRecord, destination.InitializationRecord);
        Assert.Equal(0UL, source.LoadState(checkpoint).UpdateCount);
    }

    /// <summary>Individually valid historical reset evidence must still belong to the restored lineage.</summary>
    /// <param name="mismatch">The reset-event metadata field to tamper with.</param>
    [Theory]
    [InlineData("absent", Label = "missing-event")]
    [InlineData("ledger", Label = "foreign-post-ledger")]
    [InlineData("initialization", Label = "foreign-initialization")]
    [InlineData("seed", Label = "foreign-seed")]
    [InlineData("variant", Label = "foreign-variant")]
    [InlineData("generation", Label = "foreign-slice-generation")]
    [InlineData("cohort", Label = "foreign-slice-cohort")]
    public void ShouldPreserveCurrentLineageWhenResetMetadataDoesNotBindCheckpoint(string mismatch)
    {
        // Given: A real reset and codec-valid state with one independently malformed metadata binding.
        OptimizedExecution<float> native = Training<float>();
        _ = native.ResetNeurons([new NeuronCoordinate(0, 1)], OptimizerFacadeTestContext.ActionSha256);
        OptimizedTrainingSnapshot<float> before = Owner(native).Snapshot;
        NeuronResetEvent original = before.LastResetEvent!;
        NeuronResetEventSlice slice = Assert.Single(original.SelectedSlices);
        NeuronResetEventSlice changedSlice = new(
            slice.BlockNumber,
            slice.IntermediateIndex,
            mismatch == "cohort" ? slice.UpdateCohortOrdinal + 1 : slice.UpdateCohortOrdinal,
            mismatch == "generation" ? 2 : slice.NeuronResetGeneration,
            slice.UpProjectionRowSha256,
            slice.GateProjectionRowSha256,
            slice.DownProjectionColumnSha256
        );
        NeuronResetEvent? changed =
            mismatch == "absent"
                ? null
                : new(
                    original.ActionIdentitySha256,
                    mismatch == "initialization" ? new string('d', 64) : original.InitializationEventIdentitySha256,
                    original.PolicyIdentitySha256,
                    mismatch == "seed" ? "0x0000000000000124" : original.ParameterSeed,
                    mismatch == "variant" ? OptimizerVariant.HybridBlockwiseAdamW8Bit : original.OptimizerVariant,
                    [changedSlice],
                    original.PreParameterGenerationId,
                    original.PostParameterGenerationId,
                    original.PreNeuronResetGenerationLedgerSha256,
                    mismatch == "ledger" ? new string('d', 64) : original.PostNeuronResetGenerationLedgerSha256
                );
        using OptimizedExecutionCheckpoint checkpoint = OptimizedCheckpointMembers.Dump(
            OptimizedExecutionCheckpointTests.Configuration(native),
            before.Parameters,
            before.OptimizerState,
            before.GenerationLedger,
            before.InitializationRecord,
            changed
        );
        TensorViewBinding input = View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        OptimizedExecutionForwardResult<float> cache = native.Forward(
            Workload(input, false),
            input,
            "retained",
            ForwardTarget(input, false),
            retainActivationCache: true
        );

        // When: The native composition links descriptor-authenticated state to its private reset metadata.
        Assert.Throws<OptimizerException>(() => native.LoadState(checkpoint));

        // Then: No partial reset lineage or model is adopted and the old cache is still usable.
        Assert.Same(before, Owner(native).Snapshot);
        Assert.NotNull(native.Backward(Workload(Target<float>(false), false), cache, Target<float>(false), "retained"));
    }

    internal override CorruptedCheckpointScenario OpenCorruptedCheckpointScenario()
    {
        OptimizedExecution<BFloat16> native = Training<BFloat16>();
        TensorViewBinding input = View<BFloat16>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        TensorViewBinding target = Target<BFloat16>(false);
        _ = native.TrainStep(Workload(input, false), input, target, "warmup");
        return WithCleanupOnFailure(native.DumpState(), checkpoint =>
        {
            OptimizedTrainingSnapshot<BFloat16> before = Owner(native).Snapshot;
            OptimizedExecutionBackwardResult<BFloat16> gradients = native.Backward(
                Workload(target, false),
                RetainedForward(native, input, "gradients"),
                target,
                "gradients"
            );
            OptimizedExecutionForwardResult<BFloat16> cache = RetainedForward(native, input, "retained");
            return new CorruptedCheckpointScenario(
                checkpoint.OpenParameters,
                checkpoint.OpenOptimizerState,
                checkpoint.OpenGenerationLedger,
                () => _ = native.LoadState(checkpoint),
                () =>
                {
                    Assert.Same(before, Owner(native).Snapshot);
                    Assert.NotNull(native.Backward(Workload(target, false), cache, target, "retained"));
                    Assert.Equal(2UL, native.ApplyOptimizer(gradients).UpdateCount);
                },
                () => native.LoadState(checkpoint).UpdateCount,
                checkpoint
            );
        });
    }

    internal override ConfigurationMismatchScenario OpenConfigurationMismatchScenario(bool optimizerMismatch)
    {
        OptimizedExecution<BFloat16> source = Training<BFloat16>();
        return WithCleanupOnFailure(source.DumpState(), checkpoint =>
        {
            OptimizedExecution<BFloat16> destination = InitializedTraining<BFloat16>(
                Model(),
                Execution<BFloat16>(),
                optimizerMismatch
                    ? OptimizerFacadeTestContext.HybridOptimizer()
                    : OptimizerFacadeTestContext.Optimizer(),
                seed: 0x456UL
            );
            OptimizedTrainingSnapshot<BFloat16> before = Owner(destination).Snapshot;
            TensorViewBinding input = View<BFloat16>(OptimizedGraphKnownAnswerData.Input, 2, 2);
            OptimizedExecutionForwardResult<BFloat16> cache = RetainedForward(destination, input, "retained");
            return new ConfigurationMismatchScenario(
                () => destination.LoadState(checkpoint).UpdateCount,
                () =>
                {
                    Assert.Same(before, Owner(destination).Snapshot);
                    Assert.NotNull(
                        destination.Backward(
                            Workload(Target<BFloat16>(false), false),
                            cache,
                            Target<BFloat16>(false),
                            "retained"
                        )
                    );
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
        OptimizedExecution<BFloat16> native = Training<BFloat16>();
        OptimizedTrainingSnapshot<BFloat16> before = Owner(native).Snapshot;
        ConfigurationRecord configuration = OptimizedExecutionCheckpointTests.Configuration(native);
        OptimizedParameterCandidate[] candidates =
        [
            .. before.Parameters.Select(entry => new OptimizedParameterCandidate(
                entry.Name,
                entry.Name.CanonicalName == "output_projection.bias"
                    ? View<float>([float.MaxValue, 0.0F], 2)
                    : entry.Tensor
            )),
        ];
        OptimizedParameterRegistry parameters = OptimizedParameterRegistry.Create(configuration, candidates);
        OptimizerState state = OptimizerStateFactory.Create(
            configuration.OptimizerConfiguration!,
            ParameterShapePlan.Create(native.ModelConfiguration),
            new OptimizerParameterSourceAdapter(parameters)
        );
        return WithCleanupOnFailure(
            OptimizedCheckpointMembers.Dump(
                configuration,
                parameters,
                state,
                before.GenerationLedger,
                before.InitializationRecord,
                null
            ),
            checkpoint =>
            {
                TensorViewBinding input = View<BFloat16>(OptimizedGraphKnownAnswerData.Input, 2, 2);
                OptimizedExecutionForwardResult<BFloat16> cache = RetainedForward(native, input, "retained");
                return new ComputeOverflowScenario(
                    () => _ = native.LoadState(checkpoint),
                    act => Assert.Equal(KernelException.NonFinite, Assert.Throws<KernelException>(act).Code),
                    () =>
                    {
                        Assert.Same(before, Owner(native).Snapshot);
                        Assert.NotNull(
                            native.Backward(
                                Workload(Target<BFloat16>(false), false),
                                cache,
                                Target<BFloat16>(false),
                                "retained"
                            )
                        );
                    },
                    checkpoint.ParameterByteCount,
                    checkpoint.OpenParameters,
                    checkpoint
                );
            }
        );
    }

    private static OptimizedExecutionForwardResult<TStorage> RetainedForward<TStorage>(
        OptimizedExecution<TStorage> owner,
        TensorViewBinding input,
        string tag
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return owner.Forward(
            Workload(input, false),
            input,
            tag,
            ForwardTarget(input, false),
            retainActivationCache: true
        );
    }

    internal override MissingTrainingStateScenario OpenMissingTrainingStateScenario()
    {
        OptimizedExecution<float> graph = OptimizedExecution.CreateGraph<float>(
            Model(),
            Execution<float>(),
            Parameters(Model())
        );
        OptimizedExecution<float> native = Training<float>();
        OptimizedTrainingSnapshot<float> before = Owner(native).Snapshot;
        OptimizedExecutionCheckpoint checkpoint = native.DumpState();
        TensorViewBinding input = View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        return new MissingTrainingStateScenario(
            () => _ = graph.DumpState(),
            () => _ = graph.LoadState(checkpoint),
            () => _ = native.LoadState(null!),
            () =>
            {
                Assert.Same(before, Owner(native).Snapshot);
                Assert.NotNull(
                    graph.Predict(
                        new WorkloadConfiguration(checked((int)input.Descriptor.Shape[0]), null),
                        input,
                        "after-refusal"
                    )
                );
            },
            checkpoint
        );
    }
}
