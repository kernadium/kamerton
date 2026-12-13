using System;
using System.IO;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.TrainingState;
using Kamerton.OptimizerSupport;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;
using static Kamerton.Educational.Tests.TrainingState.TrainingStateCheckpointTestData;
using static Kamerton.TestSupport.Execution.PersistedExecutionInputs;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>Complete native checkpoints retain existing bytes, optimizer ages and reset lineage.</summary>
public sealed class EducationalExecutionCheckpointTests : TrainingMatrixSuite
{
    /// <summary>
    /// Real trained/reset states round-trip through the same codecs and continue with identical updates.
    /// </summary>
    protected override void AssertTrainingMatrixCase(bool bfloat16, bool crossEntropy, bool hybrid)
    {
        // Given: Nonfresh state and reset generations, with eligible 4096-element q8 block matrices.
        (ModelConfiguration model, EducationalExecution source) = CreateTrainedAndResetCheckpointSource(
            bfloat16,
            crossEntropy,
            hybrid
        );
        EducationalExecutionSnapshot retained = source.Snapshot;
        TrainingStateCheckpointFixture expected = Capture(Owner(source));
        EducationalExecutionBackwardResult gradients = Gradients(source, crossEntropy, "gradients");
        EducationalExecutionForwardResult cache = RetainedForward(source, crossEntropy, "retained");

        // When: Native dump leaves current authority intact; another owner restores the complete checkpoint.
        using EducationalExecutionCheckpoint checkpoint = source.DumpState();
        Assert.NotNull(source.Backward(Workload(crossEntropy), cache, Target(crossEntropy), "retained"));
        AssertCheckpointBytes(expected, checkpoint);
        EducationalExecution restored = InitializedTraining(
            model,
            Execution(bfloat16),
            EducationalExecutionTestContext.Optimizer(hybrid),
            parameterSeed: 0x456UL
        );
        EducationalExecutionSnapshot loaded = EducationalExecutionPublicConsumer.Restore(restored, checkpoint);

        // Then: State/lineage bytes agree, subsequent updates agree, and repeated loading never consumes the handle.
        Assert.Equal(1UL, loaded.UpdateCount);
        Assert.Equal(retained.ParameterGenerationId, loaded.ParameterGenerationId);
        Assert.Equal(
            EducationalExecutionTestContext
                .Configuration(model, EducationalExecutionTestContext.Optimizer(hybrid), bfloat16)
                .ConfigurationSha256,
            checkpoint.ConfigurationSha256
        );
        Assert.Equal(
            1,
            Assert.Single(Owner(restored).Snapshot.GenerationLedger.NeuronResetGenerationEntries).NeuronResetGeneration
        );
        using (EducationalExecutionCheckpoint restoredDump = restored.DumpState())
        {
            AssertCheckpointBytes(expected, restoredDump);
        }

        _ = source.ApplyOptimizer(gradients);
        EducationalExecutionStepResult resumed = restored.TrainStep(
            Workload(crossEntropy),
            Input(),
            Target(crossEntropy),
            "resume"
        );
        Assert.Equal(source.Snapshot.ParameterGenerationId, resumed.Snapshot.ParameterGenerationId);
        Assert.Equal(2UL, resumed.Snapshot.UpdateCount);
        // The separate backward/apply retains its original workload and exact phase identities, like a combined step.
        Assert.Equal(
            Owner(source).Snapshot.SourceConfigurationSha256,
            Owner(restored).Snapshot.SourceConfigurationSha256
        );
        _ = source.LoadState(checkpoint);
        _ = source.TrainStep(Workload(crossEntropy), Input(), Target(crossEntropy), "resume");
        using (EducationalExecutionCheckpoint resumedDump = restored.DumpState())
        {
            AssertCheckpointBytes(Capture(Owner(source)), resumedDump);
        }
        AssertCheckpointBytes(expected, checkpoint);
        EducationalExecutionBackwardResult oldGradients = Gradients(restored, crossEntropy, "old");
        EducationalExecutionForwardResult oldCache = RetainedForward(restored, crossEntropy, "old-cache");
        Assert.Equal(1UL, restored.LoadState(checkpoint).UpdateCount);
        Assert.Throws<ArgumentException>(() => restored.ApplyOptimizer(oldGradients));
        Assert.Throws<Kamerton.Educational.Kernels.OperatorException>(() =>
            restored.Backward(Workload(crossEntropy), oldCache, Target(crossEntropy), "old-cache")
        );
        Assert.Equal(1UL, retained.UpdateCount);
    }

    /// <summary>One backward over a fresh retained forward under one batch identity.</summary>
    private static EducationalExecutionBackwardResult Gradients(
        EducationalExecution execution,
        bool crossEntropy,
        string identity
    )
    {
        return execution.Backward(
            Workload(crossEntropy),
            RetainedForward(execution, crossEntropy, identity),
            Target(crossEntropy),
            identity
        );
    }

    /// <summary>A forward that retains its activation cache for a later backward.</summary>
    private static EducationalExecutionForwardResult RetainedForward(
        EducationalExecution execution,
        bool crossEntropy,
        string identity
    )
    {
        return execution.Forward(
            Workload(crossEntropy),
            Input(),
            identity,
            Target(crossEntropy),
            retainActivationCache: true
        );
    }

    /// <summary>Update counts above the exact-double range remain uint64 state, not reconstructed receipts.</summary>
    [Theory]
    [InlineData(9_007_199_254_740_993UL, Label = "above-exact-double")]
    [InlineData(ulong.MaxValue, Label = "uint64-maximum")]
    public void ShouldPreserveExactUpdateCountWhenCheckpointContainsWideAge(ulong updateCount)
    {
        // Given: Existing authenticated state with unchanged moments/products and an exact wide receipt.
        EducationalExecution native = Training();
        EducationalTrainingSnapshot initial = Owner(native).Snapshot;
        UpdateCohortAgeState ages = UpdateCohortAgeState.CreateAuthenticated(
            (ulong)initial.OptimizerState.CohortAges.FirstBetaProduct.Length,
            initial.OptimizerState.CohortAges.FirstBetaProduct,
            initial.OptimizerState.CohortAges.SecondBetaProduct,
            updateCount
        );
        OptimizerState state = OptimizerState.CreateAuthenticated(
            initial.OptimizerState.Payload,
            ages,
            initial.OptimizerState.ParameterGenerationId
        );
        EducationalTrainingState source = new(
            EducationalExecutionTestContext.Configuration(Model(), EducationalExecutionTestContext.Optimizer(), false),
            initial.Parameters,
            state,
            initial.GenerationLedger,
            initial.InitializationRecord
        );
        using EducationalExecutionCheckpoint checkpoint = source.DumpCheckpoint();

        // When: The native owner loads and dumps those exact codec bytes.
        EducationalExecutionSnapshot result = native.LoadState(checkpoint);
        using EducationalExecutionCheckpoint roundTrip = native.DumpState();

        // Then: Metadata and the encoded update-count record retain every bit.
        Assert.Equal(updateCount, checkpoint.UpdateCount);
        Assert.Equal(updateCount, result.UpdateCount);
        Assert.Equal(updateCount, roundTrip.UpdateCount);
        Assert.Equal(ReadMember(checkpoint.OpenOptimizerState), ReadMember(roundTrip.OpenOptimizerState));
    }

    /// <summary>
    /// Checkpoint storage is privately owned and disposal does not erase immutable identity metadata.
    /// </summary>
    [Fact]
    public void ShouldRefuseNewReadsAndLoadsWhenCheckpointIsDisposed()
    {
        // Given: A handle with independently opened caller-owned read streams.
        EducationalExecution native = Training();
        EducationalExecutionCheckpoint checkpoint = native.DumpState();
        string identity = checkpoint.CompositeSha256;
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
            Assert.False(first.CanWrite);
            Assert.True(first.CanRead);
            _ = first.ReadByte();
            Assert.Equal(0L, second.Position);
        }

        // When: The caller closes every read stream, then disposes the checkpoint twice.
        checkpoint.Dispose();
        checkpoint.Dispose();

        // Then: Existing identities remain readable, but new member reads and restoration fail predictably.
        Assert.Equal(identity, checkpoint.CompositeSha256);
        Assert.Equal(0UL, checkpoint.UpdateCount);
        Assert.All(members, open => Assert.Throws<ObjectDisposedException>(() => open()));
        Assert.Throws<ObjectDisposedException>(() => native.LoadState(checkpoint));
        Assert.Throws<ObjectDisposedException>(() =>
        {
            _ = checkpoint.LastResetEventPayload.Length;
        });
        Assert.Empty(typeof(EducationalExecutionCheckpoint).GetConstructors());
        Assert.True(typeof(EducationalExecutionCheckpoint).IsSealed);
    }

    private static void AssertCheckpointBytes(
        TrainingStateCheckpointFixture expected,
        EducationalExecutionCheckpoint actual
    )
    {
        Assert.Equal(expected.Artifact.ParameterArtifact.ParameterGenerationId, actual.ParameterGenerationId);
        Assert.Equal(expected.Artifact.ParameterArtifact.ByteCount, actual.ParameterByteCount);
        Assert.Equal(expected.Artifact.ParameterArtifact.Sha256, actual.ParameterSha256);
        Assert.Equal(expected.Artifact.CompositeSha256, actual.CompositeSha256);
        Assert.Equal(expected.ParameterBytes, ReadMember(actual.OpenParameters));
        Assert.Equal(expected.OptimizerPayloads.DescriptorBytes.ToArray(), ReadMember(actual.OpenOptimizerDescriptor));
        Assert.Equal(expected.OptimizerPayloads.StateTensorPackBytes.ToArray(), ReadMember(actual.OpenOptimizerState));
        Assert.Equal(
            expected.OptimizerPayloads.NeuronResetGenerationLedgerBytes.ToArray(),
            ReadMember(actual.OpenGenerationLedger)
        );
        Assert.Equal(expected.Artifact.LastResetEventPayload.ToArray(), actual.LastResetEventPayload.ToArray());
        Assert.Equal(expected.Artifact.LastResetEventSha256, actual.LastResetEventSha256);
        Assert.Equal(
            actual.ParameterSha256,
            Convert.ToHexStringLower(SHA256.HashData(ReadMember(actual.OpenParameters)))
        );
    }
}
