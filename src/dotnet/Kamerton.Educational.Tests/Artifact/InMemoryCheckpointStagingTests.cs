using System;
using System.IO;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Runner;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.InMemory;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Artifact;

/// <summary>Existing private byte ports retain exact extents, shared budgets and source ownership in memory.</summary>
public sealed class InMemoryCheckpointStagingTests
{
    /// <summary>The last completed source lease, not the staging scope, owns all three optimizer members.</summary>
    [Fact]
    public void ShouldKeepCompletedSourcesReadableWhenStageSetIsDisposed()
    {
        // Given: Three sealed members that together fill one shared store.
        InMemoryStagedArtifactStore store = new(3);
        InMemoryOptimizerArtifactStageSet stages = new(store);
        WriteMember(stages, OptimizerArtifactMember.Descriptor, [11]);
        WriteMember(stages, OptimizerArtifactMember.StateTensorPack, [22]);
        WriteMember(stages, OptimizerArtifactMember.NeuronResetGenerationLedger, [33]);
        IOptimizerBoundedByteSource state = stages.Reopen(OptimizerArtifactMember.StateTensorPack);
        IOptimizerBoundedByteSource ledger = stages.Reopen(OptimizerArtifactMember.NeuronResetGenerationLedger);

        // When: Completion transfers ownership to sources and the old stage set is disposed.
        stages.Complete();
        stages.Dispose();

        // Then: Readers are fresh/read-only; capacity is released only after the last source lease closes.
        using (Stream first = state.OpenSource())
        using (Stream second = state.OpenSource())
        {
            Assert.False(first.CanWrite);
            Assert.Equal(22, first.ReadByte());
            Assert.Equal(0L, second.Position);
            Assert.Equal(22, second.ReadByte());
        }
        Assert.Throws<ArtifactWriteException>(() => store.Stage("occupied", new MemoryStream([9]), 1, "extra"));
        Assert.IsAssignableFrom<IDisposable>(state).Dispose();
        Assert.Throws<ObjectDisposedException>(state.OpenSource);
        using (Stream reader = ledger.OpenSource())
        {
            Assert.Equal(33, reader.ReadByte());
        }
        Assert.Throws<ArtifactWriteException>(() => store.Stage("occupied", new MemoryStream([9]), 1, "extra"));
        Assert.IsAssignableFrom<IDisposable>(ledger).Dispose();
        StagedArtifact replacement = store.Stage("replacement", new MemoryStream([1, 2, 3]), 3, "replacement");
        Assert.Equal(StagedArtifactDeleteResult.StagedRemoved, store.Delete(replacement));
    }

    /// <summary>Underwriting and overwriting refuse before a malformed member can be sealed or retained.</summary>
    [Theory]
    [InlineData(1, 2, Label = "underwritten")]
    [InlineData(2, 1, Label = "overwritten")]
    public void ShouldReleasePartialStorageWhenExactMemberExtentIsWrong(int actual, int declared)
    {
        // Given: A private exact member and a source with the wrong physical extent.
        InMemoryStagedArtifactStore store = new(3);
        using InMemoryOptimizerArtifactStageSet stages = new(store);
        IOptimizerBoundedByteSink sink = stages.BeginExact(
            OptimizerArtifactMember.StateTensorPack,
            checked((ulong)declared)
        );

        // When: The exact-length writer refuses and the composing operation aborts its stages.
        Assert.ThrowsAny<IOException>(() =>
        {
            using Stream destination = sink.OpenDestination();
            destination.Write(new byte[actual]);
        });
        stages.Abort();

        // Then: No malformed member reopens, and every byte of the store budget is reusable.
        Assert.Throws<InvalidOperationException>(() => stages.Reopen(OptimizerArtifactMember.StateTensorPack));
        StagedArtifact replacement = store.Stage("replacement", new MemoryStream([1, 2, 3]), 3, "replacement");
        Assert.Equal(3UL, replacement.ByteCount);
        _ = store.Delete(replacement);
    }

    /// <summary>An aborted scope invalidates even an already opened source port and reclaims partial members.</summary>
    [Fact]
    public void ShouldInvalidateBorrowedSourcesWhenIncompleteStageSetAborts()
    {
        // Given: A sealed member has a source lease, but the whole artifact is still incomplete.
        InMemoryStagedArtifactStore store = new(2);
        using InMemoryOptimizerArtifactStageSet stages = new(store);
        WriteMember(stages, OptimizerArtifactMember.StateTensorPack, [1, 2]);
        IOptimizerBoundedByteSource source = stages.Reopen(OptimizerArtifactMember.StateTensorPack);

        // When: The outer operation aborts before Complete.
        stages.Abort();
        stages.Abort();

        // Then: Old ports refuse, disposing them is harmless and the shared capacity was reclaimed.
        Assert.Throws<InvalidOperationException>(source.OpenSource);
        Assert.IsAssignableFrom<IDisposable>(source).Dispose();
        StagedArtifact replacement = store.Stage("replacement", new MemoryStream([3, 4]), 2, "replacement");
        _ = store.Delete(replacement);
    }

    /// <summary>
    /// Parameter bytes, reset payload and optimizer members cannot each consume an independent full budget.
    /// </summary>
    [Fact]
    public void ShouldRefuseBeforeReadingNextMemberWhenCompleteCheckpointStoreIsFull()
    {
        // Given: Parameter and reset bytes already occupy two bytes of a three-byte shared budget.
        InMemoryStagedArtifactStore store = new(3);
        InMemoryCheckpointParameterStage parameters = new(store, resetPayloadByteCount: 1);
        using (Stream destination = parameters.OpenStagingDestination())
        {
            destination.Write([7]);
        }
        parameters.PublishCreateOnce(new TensorPackWriteResult(1, Convert.ToHexStringLower(SHA256.HashData([7]))));
        using InMemoryOptimizerArtifactStageSet stages = new(store);
        WriteMember(stages, OptimizerArtifactMember.StateTensorPack, [8]);

        // When: The next declared member would exceed the one total budget, before it opens a destination.
        ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(() =>
            stages.BeginExact(OptimizerArtifactMember.NeuronResetGenerationLedger, 1)
        );

        // Then: Refusal has the existing resource code; cleanup returns parameter, metadata and optimizer capacity.
        Assert.Equal(ArtifactWriteException.OutputResourceLimitExceeded, error.Code);
        stages.Abort();
        parameters.Dispose();
        parameters.Dispose();
        StagedArtifact replacement = store.Stage("replacement", new MemoryStream([1, 2, 3]), 3, "replacement");
        _ = store.Delete(replacement);
    }

    /// <summary>The memory adapter preserves the existing closed member set and one-write/one-seal lifecycle.</summary>
    [Fact]
    public void ShouldRefuseInvalidTransitionsWhenMemberSetHasNotCompleted()
    {
        // Given: One fresh stage set and the existing exact state member.
        InMemoryStagedArtifactStore store = new(8);
        using InMemoryOptimizerArtifactStageSet stages = new(store);
        IOptimizerBoundedByteSink sink = stages.BeginExact(OptimizerArtifactMember.StateTensorPack, 1);

        // When: Callers try missing-member completion, unsealed reads or duplicate write/seal/member transitions.
        Assert.Throws<InvalidOperationException>(stages.Complete);
        Assert.Throws<InvalidOperationException>(() => stages.Reopen(OptimizerArtifactMember.StateTensorPack));
        using (Stream destination = sink.OpenDestination())
        {
            destination.Write([9]);
        }
        Assert.Throws<InvalidOperationException>(sink.OpenDestination);
        PayloadIdentity identity = stages.Seal(OptimizerArtifactMember.StateTensorPack);
        Assert.Throws<InvalidOperationException>(() => stages.Seal(OptimizerArtifactMember.StateTensorPack));
        Assert.Throws<InvalidOperationException>(() => stages.BeginExact(OptimizerArtifactMember.StateTensorPack, 1));
        Assert.Throws<OptimizerException>(() => stages.BeginExact(OptimizerArtifactMember.Descriptor, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => stages.BeginExact((OptimizerArtifactMember)999, 1));

        // Then: The one valid member still has exactly its independently computed byte identity.
        Assert.Equal(1UL, identity.ByteCount);
        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData([9])), identity.Sha256);
    }

    private static void WriteMember(
        InMemoryOptimizerArtifactStageSet stages,
        OptimizerArtifactMember member,
        byte[] bytes
    )
    {
        IOptimizerBoundedByteSink sink = stages.BeginExact(member, checked((ulong)bytes.Length));
        using (Stream destination = sink.OpenDestination())
        {
            destination.Write(bytes);
        }

        _ = stages.Seal(member);
    }
}
