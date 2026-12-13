using System;
using System.IO;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Neurons.ResetOperations;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;
using static Kamerton.Educational.Tests.TrainingState.TrainingStateCheckpointTestData;
using static Kamerton.TestSupport.Execution.PersistedExecutionInputs;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>One total payload budget selects private memory without changing checkpoint bytes or training.</summary>
public sealed class EducationalExecutionMemoryCheckpointTests : TrainingMatrixSuite
{
    /// <summary>
    /// Real trained/reset checkpoints have identical bytes and subsequent updates across storage backends.
    /// </summary>
    protected override void AssertTrainingMatrixCase(bool bfloat16, bool crossEntropy, bool hybrid)
    {
        // Given: Existing codecs and actual q8-eligible matrices, with training after a historical reset event.
        (ModelConfiguration model, EducationalExecution source) = CreateTrainedAndResetCheckpointSource(
            bfloat16,
            crossEntropy,
            hybrid
        );
        _ = source.TrainStep(Workload(crossEntropy), Input(), Target(crossEntropy), "after-reset");
        using EducationalExecutionCheckpoint filesystem = source.DumpState();
        EducationalExecutionBackwardResult gradients = source.Backward(
            Workload(crossEntropy),
            source.Forward(
                Workload(crossEntropy),
                Input(),
                "gradients",
                Target(crossEntropy),
                retainActivationCache: true
            ),
            Target(crossEntropy),
            "gradients"
        );
        EducationalExecutionForwardResult cache = source.Forward(
            Workload(crossEntropy),
            Input(),
            "retained",
            Target(crossEntropy),
            retainActivationCache: true
        );

        // When: The non-friend overload uses exactly the complete serialized payload extent as one shared budget.
        using EducationalExecutionCheckpoint memory = EducationalExecutionPublicConsumer.DumpInMemory(
            source,
            PayloadByteCount(filesystem)
        );
        AssertSameBytes(filesystem, memory);
        using (Stream parameters = memory.OpenParameters())
        {
            Assert.IsNotType<FileStream>(parameters);
            Assert.False(parameters.CanWrite);
        }
        EducationalExecution restored = InitializedTraining(
            model,
            Execution(bfloat16),
            EducationalExecutionTestContext.Optimizer(hybrid),
            parameterSeed: 0x456UL
        );
        Assert.Equal(2UL, EducationalExecutionPublicConsumer.Restore(restored, memory).UpdateCount);

        // Then: Dump does not consume authority; resume produces the same state, and retained bytes survive later
        // updates.
        Assert.NotNull(source.Backward(Workload(crossEntropy), cache, Target(crossEntropy), "retained"));
        Assert.Equal(3UL, source.ApplyOptimizer(gradients).UpdateCount);
        Assert.Equal(
            3UL,
            restored.TrainStep(Workload(crossEntropy), Input(), Target(crossEntropy), "resume").Snapshot.UpdateCount
        );
        // Separate backward/apply and a combined step retain the same original workload and phase identities.
        Assert.Equal(
            Owner(source).Snapshot.SourceConfigurationSha256,
            Owner(restored).Snapshot.SourceConfigurationSha256
        );
        _ = source.LoadState(memory);
        _ = source.TrainStep(Workload(crossEntropy), Input(), Target(crossEntropy), "resume");
        using EducationalExecutionCheckpoint sourceNext = source.DumpState();
        using EducationalExecutionCheckpoint restoredNext = restored.DumpState(PayloadByteCount(sourceNext));
        AssertSameBytes(sourceNext, restoredNext);
        AssertSameBytes(filesystem, memory);
        Assert.Equal(2UL, restored.LoadState(memory).UpdateCount);
        Assert.Equal(2UL, restored.LoadState(memory).UpdateCount);
        AssertSameBytes(filesystem, memory);
    }

    /// <summary>One byte below the entire checkpoint refuses even when every individual member would fit.</summary>
    [Theory]
    [InlineData(false, Label = "without-reset")]
    [InlineData(true, Label = "includes-reset-event")]
    public void ShouldPreserveStateAndAllowRetryWhenTotalPayloadBudgetIsInsufficient(bool reset)
    {
        // Given: Nonfresh state, optional reset metadata and separately retained backward authority.
        EducationalExecution native = Training(bfloat16: true);
        _ = native.TrainStep(Workload(false), Input(), Target(false), "warmup");
        if (reset)
        {
            _ = native.ResetNeurons([new NeuronCoordinate(0, 1)], NeuronResetOperationTestData.ActionIdentity);
        }
        EducationalTrainingSnapshot before = Owner(native).Snapshot;
        using EducationalExecutionCheckpoint filesystem = native.DumpState();
        ulong completeByteCount = PayloadByteCount(filesystem);
        EducationalExecutionBackwardResult gradients = native.Backward(
            Workload(false),
            native.Forward(Workload(false), Input(), "gradients", Target(false), retainActivationCache: true),
            Target(false),
            "gradients"
        );
        EducationalExecutionForwardResult cache = native.Forward(
            Workload(false),
            Input(),
            "retained",
            Target(false),
            retainActivationCache: true
        );

        // When: The one shared budget is short, then the same owner retries with the exact complete extent.
        Assert.ThrowsAny<IOException>(() => native.DumpState(completeByteCount - 1));
        using EducationalExecutionCheckpoint retry = native.DumpState(completeByteCount);

        // Then: No state or authority changed and the retried memory checkpoint is byte-identical.
        Assert.Same(before, Owner(native).Snapshot);
        AssertSameBytes(filesystem, retry);
        Assert.NotNull(native.Backward(Workload(false), cache, Target(false), "retained"));
        Assert.Equal(2UL, native.ApplyOptimizer(gradients).UpdateCount);
    }

    /// <summary>
    /// Memory handles have the same read-only fresh-stream and disposal ownership as filesystem handles.
    /// </summary>
    [Fact]
    public void ShouldRefuseNewAccessWhenMemoryCheckpointHasBeenDisposed()
    {
        // Given: One private-memory checkpoint and an owner whose current cache is independent of it.
        EducationalExecution native = Training();
        using EducationalExecutionCheckpoint filesystem = native.DumpState();
        EducationalExecutionCheckpoint checkpoint = native.DumpState(PayloadByteCount(filesystem));
        EducationalExecutionForwardResult cache = native.Forward(
            Workload(false),
            Input(),
            "retained",
            Target(false),
            retainActivationCache: true
        );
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
            Assert.NotEqual(-1, first.ReadByte());
            Assert.Equal(0L, second.Position);
        }

        // When: All caller read leases close before the handle is disposed twice.
        checkpoint.Dispose();
        checkpoint.Dispose();

        // Then: Metadata remains readable, new access refuses and the owner's cache remains current.
        Assert.Equal(identity, checkpoint.CompositeSha256);
        Assert.All(members, open => Assert.Throws<ObjectDisposedException>(open));
        Assert.Throws<ObjectDisposedException>(() => native.LoadState(checkpoint));
        Assert.NotNull(native.Backward(Workload(false), cache, Target(false), "retained"));
    }

    /// <summary>
    /// A memory budget neither supplies optimizer state nor permits an unbounded zero-value shortcut.
    /// </summary>
    [Fact]
    public void ShouldRefuseBeforeDumpWhenBudgetIsZeroOrOwnerIsGraphOnly()
    {
        // Given: Existing training and graph-only owners.
        EducationalExecution native = Training();
        EducationalExecution graph = InitializedGraph(Model(), Execution(false));
        EducationalTrainingSnapshot before = Owner(native).Snapshot;

        // When: Public callers request a zero budget or a checkpoint without optimizer state.
        Assert.Throws<ArgumentOutOfRangeException>(() => native.DumpState(0));
        Assert.Throws<InvalidOperationException>(() => graph.DumpState(1));

        // Then: Neither refusal changes existing execution state.
        Assert.Same(before, Owner(native).Snapshot);
        Assert.NotNull(graph.Predict(PredictionWorkload(), Input(), "after-refusal"));
    }

    private static ulong PayloadByteCount(EducationalExecutionCheckpoint checkpoint)
    {
        using Stream state = checkpoint.OpenOptimizerState();
        using Stream descriptor = checkpoint.OpenOptimizerDescriptor();
        using Stream ledger = checkpoint.OpenGenerationLedger();
        return checked(
            checkpoint.ParameterByteCount
            + (ulong)state.Length
            + (ulong)descriptor.Length
            + (ulong)ledger.Length
            + (ulong)checkpoint.LastResetEventPayload.Length
        );
    }

    private static void AssertSameBytes(EducationalExecutionCheckpoint expected, EducationalExecutionCheckpoint actual)
    {
        Assert.Equal(expected.ConfigurationSha256, actual.ConfigurationSha256);
        Assert.Equal(expected.ParameterGenerationId, actual.ParameterGenerationId);
        Assert.Equal(expected.UpdateCount, actual.UpdateCount);
        Assert.Equal(expected.CompositeSha256, actual.CompositeSha256);
        Assert.Equal(expected.LastResetEventSha256, actual.LastResetEventSha256);
        Assert.Equal(expected.LastResetEventPayload.ToArray(), actual.LastResetEventPayload.ToArray());
        Assert.Equal(ReadMember(expected.OpenParameters), ReadMember(actual.OpenParameters));
        Assert.Equal(ReadMember(expected.OpenOptimizerState), ReadMember(actual.OpenOptimizerState));
        Assert.Equal(ReadMember(expected.OpenOptimizerDescriptor), ReadMember(actual.OpenOptimizerDescriptor));
        Assert.Equal(ReadMember(expected.OpenGenerationLedger), ReadMember(actual.OpenGenerationLedger));
    }
}
