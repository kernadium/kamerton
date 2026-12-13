using System;
using System.IO;
using System.Numerics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.State;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.OptimizerSupport;
using Kamerton.TensorPack;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;
using static Kamerton.TestSupport.Execution.PersistedExecutionInputs;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>
/// Native checkpoint composition preserves the existing dotnet_optimized member bytes and typed training lineage.
/// </summary>
public sealed class OptimizedExecutionCheckpointTests : TrainingMatrixSuite
{
    /// <summary>Real trained/reset states continue with identical updates after repeated non-friend loads.</summary>
    protected override void AssertTrainingMatrixCase(bool bfloat16, bool crossEntropy, bool hybrid)
    {
        // Given: Existing typed fixtures, including actual 4096-element q8 block matrices.
        Action verify = bfloat16
            ? () => VerifyRoundTrip<BFloat16>(crossEntropy, hybrid)
            : () => VerifyRoundTrip<float>(crossEntropy, hybrid);

        // When: The native consumer restores a checkpoint captured after train/reset/train.
        Exception? failure = Record.Exception(verify);

        // Then: The helper checks exact member bytes, subsequent updates, historical events and retained authority.
        Assert.Null(failure);
    }

    /// <summary>Diagnostic update counts retain their uint64 representation across physical checkpoint I/O.</summary>
    [Theory]
    [InlineData(9_007_199_254_740_993UL, Label = "above-exact-double")]
    [InlineData(ulong.MaxValue, Label = "uint64-maximum")]
    public void ShouldPreserveEveryCountBitWhenCheckpointAgeExceedsDoublePrecision(ulong updateCount)
    {
        // Given: Existing authenticated moments/products with an exact wide diagnostic count.
        OptimizedExecution<float> native = Training<float>();
        OptimizedTrainingSnapshot<float> initial = Owner(native).Snapshot;
        UpdateCohortAgeState ages = UpdateCohortAgeState.CreateAuthenticated(
            checked((ulong)initial.OptimizerState.CohortAges.FirstBetaProduct.Length),
            initial.OptimizerState.CohortAges.FirstBetaProduct,
            initial.OptimizerState.CohortAges.SecondBetaProduct,
            updateCount
        );
        OptimizerState state = OptimizerState.CreateAuthenticated(
            initial.OptimizerState.Payload,
            ages,
            initial.OptimizerState.ParameterGenerationId
        );
        OptimizedTrainingState<float> source = new(
            Configuration(native),
            initial.Parameters,
            state,
            initial.GenerationLedger,
            initial.InitializationRecord
        );
        using OptimizedExecutionCheckpoint checkpoint = source.DumpCheckpoint();

        // When: A native destination loads the complete state, then emits the same codec members.
        OptimizedExecutionSnapshot restored = native.LoadState(checkpoint);
        using OptimizedExecutionCheckpoint roundTrip = native.DumpState();

        // Then: Both metadata and encoded age words preserve their complete unsigned domain.
        Assert.Equal(updateCount, checkpoint.UpdateCount);
        Assert.Equal(updateCount, restored.UpdateCount);
        Assert.Equal(updateCount, roundTrip.UpdateCount);
        Assert.Equal(ReadMember(checkpoint.OpenOptimizerState), ReadMember(roundTrip.OpenOptimizerState));
    }

    /// <summary>
    /// Disposal closes storage ownership without erasing immutable identities or affecting the execution owner.
    /// </summary>
    [Fact]
    public void ShouldRefuseNewReadsAndLoadsWhenCheckpointStorageIsDisposed()
    {
        // Given: A checkpoint with separate read-only streams and a still-current forward cache.
        OptimizedExecution<float> native = Training<float>();
        OptimizedExecutionForwardResult<float> cache = native.Forward(
            Workload(View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2), false),
            View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2),
            "retained",
            ForwardTarget(View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2), false),
            retainActivationCache: true
        );
        OptimizedTrainingSnapshot<float> before = Owner(native).Snapshot;
        OptimizedExecutionCheckpoint checkpoint = native.DumpState();
        string identity = checkpoint.OptimizerDescriptorSha256;
        Func<Stream>[] members =
        [
            checkpoint.OpenParameters,
            checkpoint.OpenOptimizerState,
            checkpoint.OpenOptimizerDescriptor,
            checkpoint.OpenGenerationLedger,
        ];
        foreach (Func<Stream> open in members)
        {
            using Stream first = open();
            using Stream second = open();
            Assert.True(first.CanRead);
            Assert.False(first.CanWrite);
            Assert.Equal(0L, second.Position);
            Assert.NotEqual(-1, first.ReadByte());
            Assert.Equal(0L, second.Position);
        }

        // When: All read leases have closed and the owning handle is disposed twice.
        checkpoint.Dispose();
        checkpoint.Dispose();

        // Then: New reads and loads refuse predictably; immutable metadata and live training state survive.
        Assert.Equal(identity, checkpoint.OptimizerDescriptorSha256);
        Assert.Equal(before.Parameters.ParameterGenerationId, checkpoint.ParameterGenerationId);
        Assert.Equal(0UL, checkpoint.UpdateCount);
        Assert.Equal(
            ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(Configuration(native))),
            checkpoint.ConfigurationSha256
        );
        Assert.Null(checkpoint.LastResetEventSha256);
        Assert.All(members, open => Assert.Throws<ObjectDisposedException>(open));
        Assert.Throws<ObjectDisposedException>(() => checkpoint.LastResetEventPayload.Length);
        Assert.Throws<ObjectDisposedException>(() => native.LoadState(checkpoint));
        Assert.Same(before, Owner(native).Snapshot);
        Assert.NotNull(native.Backward(Workload(Target<float>(false), false), cache, Target<float>(false), "retained"));
        Assert.True(typeof(OptimizedExecutionCheckpoint).IsSealed);
        Assert.Empty(typeof(OptimizedExecutionCheckpoint).GetConstructors());
    }

    internal static ConfigurationRecord Configuration<TStorage>(OptimizedExecution<TStorage> native)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return ConfigurationRecord.Create(
            native.ModelConfiguration,
            null,
            native.OptimizerConfiguration,
            native.ExecutionConfiguration
        );
    }

    private static void VerifyRoundTrip<TStorage>(bool crossEntropy, bool hybrid)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        // Given: Training after reset changes the current parameter generation, not the historical reset generation.
        ModelConfiguration model = new(2, hybrid ? 64 : 3, hybrid ? 64 : 2, 1, 2, true, 1.0E-6);
        OptimizerConfiguration optimizer = hybrid
            ? OptimizerFacadeTestContext.HybridOptimizer()
            : OptimizerFacadeTestContext.Optimizer();
        OptimizedExecution<TStorage> source = InitializedTraining<TStorage>(model, Execution<TStorage>(), optimizer);
        TensorViewBinding input = View<TStorage>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        TensorViewBinding target = Target<TStorage>(crossEntropy);
        _ = source.TrainStep(Workload(input, crossEntropy), input, target, "warmup");
        _ = source.ResetNeurons([new NeuronCoordinate(0, 1)], OptimizerFacadeTestContext.ActionSha256);
        _ = source.TrainStep(Workload(input, crossEntropy), input, target, "after-reset");
        OptimizedTrainingSnapshot<TStorage> saved = Owner(source).Snapshot;
        OptimizedExecutionSnapshot retained = source.Snapshot;
        float[] retainedValues = retained.Parameters["input_projection.weight"].Values.ToArray();
        OptimizedExecutionBackwardResult<TStorage> gradients = Gradients(
            source,
            input,
            target,
            crossEntropy,
            "gradients"
        );
        OptimizedExecutionForwardResult<TStorage> cache = RetainedForward(source, input, crossEntropy, "retained");

        // When: A real native dump leaves authority untouched and a different owner restores the complete state.
        using OptimizedExecutionCheckpoint checkpoint = source.DumpState();
        Assert.NotNull(source.Backward(Workload(target, crossEntropy), cache, target, "retained"));
        AssertExistingBytes(Configuration(source), saved, checkpoint);
        OptimizedExecution<TStorage> restored = InitializedTraining<TStorage>(
            model,
            Execution<TStorage>(),
            optimizer,
            seed: 0x456UL
        );
        OptimizedExecutionSnapshot loaded = OptimizedExecutionPublicConsumer.Restore(restored, checkpoint);

        // Then: The restored state uses identical moments/ages and historical reset evidence; subsequent updates agree.
        AssertRestoredLineage(saved, loaded, restored, checkpoint);
        _ = source.ApplyOptimizer(gradients);
        Assert.Equal(
            source.Snapshot.ParameterGenerationId,
            restored.TrainStep(Workload(input, crossEntropy), input, target, "resume").Snapshot.ParameterGenerationId
        );
        // Separate optimizer and combined step records differ by workload; replay the same operation for exact bytes.
        Assert.NotEqual(
            Owner(source).Snapshot.SourceConfigurationSha256,
            Owner(restored).Snapshot.SourceConfigurationSha256
        );
        _ = source.LoadState(checkpoint);
        _ = source.TrainStep(Workload(input, crossEntropy), input, target, "resume");
        using (OptimizedExecutionCheckpoint resumed = restored.DumpState())
        {
            AssertExistingBytes(Configuration(source), Owner(source).Snapshot, resumed);
        }

        OptimizedExecutionBackwardResult<TStorage> oldGradients = Gradients(
            restored,
            input,
            target,
            crossEntropy,
            "old"
        );
        OptimizedExecutionForwardResult<TStorage> oldCache = RetainedForward(
            restored,
            input,
            crossEntropy,
            "old-cache"
        );
        Assert.Equal(2UL, restored.LoadState(checkpoint).UpdateCount);
        Assert.Throws<ArgumentException>(() => restored.ApplyOptimizer(oldGradients));
        Assert.Equal(
            KernelException.StaleOrMissingCache,
            Assert
                .Throws<KernelException>(() =>
                    restored.Backward(Workload(target, crossEntropy), oldCache, target, "old-cache")
                )
                .Code
        );
        Assert.Equal(2UL, restored.LoadState(checkpoint).UpdateCount);
        AssertExistingBytes(Configuration(source), saved, checkpoint);
        Assert.Equal(retainedValues, retained.Parameters["input_projection.weight"].Values.ToArray());
        Assert.Equal(2UL, retained.UpdateCount);
    }

    /// <summary>
    /// The restored owner keeps the saved generation, reset event, ledger and exact checkpoint bytes.
    /// </summary>
    private static void AssertRestoredLineage<TStorage>(
        OptimizedTrainingSnapshot<TStorage> saved,
        OptimizedExecutionSnapshot loaded,
        OptimizedExecution<TStorage> restored,
        OptimizedExecutionCheckpoint checkpoint
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        Assert.Equal(2UL, loaded.UpdateCount);
        Assert.Equal(saved.Parameters.ParameterGenerationId, loaded.ParameterGenerationId);
        Assert.NotEqual(saved.LastResetEvent!.PostParameterGenerationId, loaded.ParameterGenerationId.Value);
        Assert.Equal(saved.LastResetEvent, Owner(restored).Snapshot.LastResetEvent);
        Assert.Equal(saved.GenerationLedger, Owner(restored).Snapshot.GenerationLedger);
        AssertExistingBytes(Configuration(restored), Owner(restored).Snapshot, checkpoint);
    }

    /// <summary>One backward over a fresh retained forward under one batch identity.</summary>
    private static OptimizedExecutionBackwardResult<TStorage> Gradients<TStorage>(
        OptimizedExecution<TStorage> execution,
        TensorViewBinding input,
        TensorViewBinding target,
        bool crossEntropy,
        string identity
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return execution.Backward(
            Workload(target, crossEntropy),
            RetainedForward(execution, input, crossEntropy, identity),
            target,
            identity
        );
    }

    /// <summary>A forward that retains its activation cache for a later backward.</summary>
    private static OptimizedExecutionForwardResult<TStorage> RetainedForward<TStorage>(
        OptimizedExecution<TStorage> execution,
        TensorViewBinding input,
        bool crossEntropy,
        string identity
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return execution.Forward(
            Workload(input, crossEntropy),
            input,
            identity,
            ForwardTarget(input, crossEntropy),
            retainActivationCache: true
        );
    }

    private static void AssertExistingBytes<TStorage>(
        ConfigurationRecord configuration,
        OptimizedTrainingSnapshot<TStorage> expected,
        OptimizedExecutionCheckpoint actual
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        using RunnerTensorPackStage parameters = new();
        EngineStateArtifact artifact = EngineStateOperations.DumpState(
            new EngineStateDumpRequest(configuration, expected.Parameters, parameters)
        );
        string configurationSha256 = ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration));
        OptimizerStateArtifactPayloads optimizer = OptimizerStateCodec.Dump(
            new OptimizerStateBindings(
                ParameterShapePlan.Create(configuration.ModelConfiguration),
                configuration.OptimizerConfiguration!,
                configurationSha256,
                new OptimizerParameterSourceAdapter(expected.Parameters),
                "fp32"
            ),
            new OptimizerStateAndLedger(
                expected.OptimizerState,
                expected.GenerationLedger,
                expected.SourceConfigurationSha256
            )
        );
        Assert.Equal(artifact.ByteCount, actual.ParameterByteCount);
        Assert.Equal(artifact.Sha256, actual.ParameterSha256);
        Assert.Equal(expected.SourceConfigurationSha256, actual.ConfigurationSha256);
        Assert.Equal(PayloadIdentity.Create(optimizer.DescriptorBytes).Sha256, actual.OptimizerDescriptorSha256);
        Assert.Equal(ReadMember(parameters.OpenStagedSource), ReadMember(actual.OpenParameters));
        Assert.Equal(optimizer.DescriptorBytes.ToArray(), ReadMember(actual.OpenOptimizerDescriptor));
        Assert.Equal(optimizer.StateTensorPackBytes.ToArray(), ReadMember(actual.OpenOptimizerState));
        Assert.Equal(optimizer.NeuronResetGenerationLedgerBytes.ToArray(), ReadMember(actual.OpenGenerationLedger));
        byte[] resetEvent = expected.LastResetEvent is null
            ? []
            : NeuronResetEventCodec.Encode(expected.LastResetEvent);
        Assert.Equal(resetEvent, actual.LastResetEventPayload.ToArray());
        Assert.Equal(
            expected.LastResetEvent is null ? null : NeuronResetEventCodec.Hash(resetEvent),
            actual.LastResetEventSha256
        );
    }
}
