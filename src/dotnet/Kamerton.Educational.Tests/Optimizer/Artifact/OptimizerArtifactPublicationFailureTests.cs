using System;
using System.IO;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Tests.Artifact.Publication;
using Kamerton.Educational.Tests.Optimizer.State;
using Kamerton.RunnerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Artifact;

/// <summary>Verifies optimizer-source failures terminate report-last publication cleanly.</summary>
public sealed class OptimizerArtifactPublicationFailureTests
{
    /// <summary>Verifies synchronous cancellation propagates and aborts prior output stages.</summary>
    [Fact]
    public void ShouldAbortPublicationWhenFinalSourceOpenIsCanceled()
    {
        // Given: two valid members followed by a ledger source canceled before opening
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        OptimizerStateArtifactPayloads payloads = context.Dump();
        CancelingSource ledger = new(checked((ulong)payloads.NeuronResetGenerationLedgerBytes.Length));
        OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Open(
            new OptimizerMemoryBoundedByteSource(payloads.DescriptorBytes),
            new OptimizerMemoryBoundedByteSource(payloads.StateTensorPackBytes),
            ledger
        );
        string directory = ArtifactPublicationTestContext.CreateTestDirectory();
        try
        {
            ArtifactPublicationPlan plan = OptimizerPlan(directory);
            using ArtifactPublicationTransaction transaction =
                ArtifactPublicationTestContext.CreateFileSystemTransaction(plan);

            // When: synchronous source acquisition surfaces ordinary cancellation
            _ = Assert.Throws<OperationCanceledException>(() =>
                OptimizerArtifactPublication.StageOutputs(transaction, sources)
            );

            // Then: earlier stages are removed, sources close, and transaction is terminal
            Assert.Empty(Directory.EnumerateFiles(directory));
            Assert.True(ledger.WasDisposed);
            _ = Assert.Throws<InvalidOperationException>(transaction.Abort);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies cancellation during dump aborts all already-written private members.</summary>
    [Fact]
    public void ShouldAbortPrivateStageWhenDescriptorCreationIsCanceled()
    {
        // Given: a runner stage that cancels only when the final descriptor begins
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        using CancelingDescriptorStageSet stageSet = new();

        // When: the synchronous dump operation reaches its injected cancellation point
        _ = Assert.Throws<OperationCanceledException>(() =>
            OptimizerStateCodec.Dump(context.Bindings, context.Candidate, stageSet)
        );

        // Then: cancellation propagates unchanged and every private stage is discarded
        Assert.True(stageSet.WasAborted);
        Assert.False(Directory.Exists(stageSet.StagingDirectory));
    }

    /// <summary>Verifies source extents are checked before any publication transfer.</summary>
    [Fact]
    public void ShouldRefuseBeforeOpeningOutputSourcesWhenDeclaredExtentChanges()
    {
        // Given: a descriptor-bound state member that advertises one additional byte
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        OptimizerStateArtifactPayloads payloads = context.Dump();
        CountingDisposableSource changedState = new(checked((ulong)payloads.StateTensorPackBytes.Length + 1UL));
        OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Open(
            new OptimizerMemoryBoundedByteSource(payloads.DescriptorBytes),
            changedState,
            new OptimizerMemoryBoundedByteSource(payloads.NeuronResetGenerationLedgerBytes)
        );
        string directory = ArtifactPublicationTestContext.CreateTestDirectory();
        try
        {
            using ArtifactPublicationTransaction transaction =
                ArtifactPublicationTestContext.CreateFileSystemTransaction(OptimizerPlan(directory));

            // When: adoption compares the source declarations with the resident descriptor
            _ = Assert.Throws<ArtifactWriteException>(() =>
                OptimizerArtifactPublication.StageOutputs(transaction, sources)
            );

            // Then: no output source opens and the composite still releases its ownership
            Assert.Equal(0, changedState.OpenCount);
            Assert.Equal(1, changedState.DisposeCount);
            Assert.Empty(Directory.EnumerateFiles(directory));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies adoption wrappers preserve exact manual-recovery evidence.</summary>
    [Fact]
    public void ShouldPreserveCleanupEvidenceWhenIdentityRefusalCannotDeleteStage()
    {
        // Given: changed state bytes plus a store that cannot clean that exact private stage
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        OptimizerStateArtifactPayloads payloads = context.Dump();
        byte[] changedState = payloads.StateTensorPackBytes.ToArray();
        changedState[^1] ^= 1;
        OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Open(
            new OptimizerMemoryBoundedByteSource(payloads.DescriptorBytes),
            new OptimizerMemoryBoundedByteSource(changedState),
            new OptimizerMemoryBoundedByteSource(payloads.NeuronResetGenerationLedgerBytes)
        );
        string directory = ArtifactPublicationTestContext.CreateTestDirectory();
        string stateDestination = Path.Combine(directory, "state_tensorpack.bin");
        try
        {
            OptimizerManualRecoveryStore store = new(stateDestination);
            using ArtifactPublicationTransaction transaction = new(OptimizerPlan(directory), store);

            // When: observed state identity disagrees and transaction cleanup also fails
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(() =>
                OptimizerArtifactPublication.StageOutputs(transaction, sources)
            );

            // Then: the outer adoption failure retains the exact recovery path
            Assert.Equal(ArtifactWriteException.OutputCleanupFailed, error.Code);
            Assert.Equal([stateDestination], error.ManualRecoveryPaths);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies neither extra nor reordered declarations widen the closed result set.</summary>
    /// <param name="orderedNames">Comma-separated request output names.</param>
    [Theory]
    [InlineData("descriptor,state_tensorpack,neuron_reset_generation_ledger,extra", Label = "extra-fourth-member")]
    [InlineData("state_tensorpack,descriptor,neuron_reset_generation_ledger", Label = "wrong-order")]
    public void ShouldRefusePublicationPlanWhenOrderedMembersAreNotExact(string orderedNames)
    {
        // Given: valid identities but a declaration that is not the exact ordered closed set
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        OptimizerStateArtifactPayloads payloads = context.Dump();
        CountingDisposableSource state = new(checked((ulong)payloads.StateTensorPackBytes.Length));
        OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Open(
            new OptimizerMemoryBoundedByteSource(payloads.DescriptorBytes),
            state,
            new OptimizerMemoryBoundedByteSource(payloads.NeuronResetGenerationLedgerBytes)
        );
        string directory = ArtifactPublicationTestContext.CreateTestDirectory();
        try
        {
            ArtifactPublicationPlan plan = ArtifactPublicationTestContext.CreatePlan(
                directory,
                orderedNames.Split(',', StringSplitOptions.None)
            );
            using ArtifactPublicationTransaction transaction =
                ArtifactPublicationTestContext.CreateFileSystemTransaction(plan);

            // When: optimizer adoption authenticates its operation-owned declaration
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(() =>
                OptimizerArtifactPublication.StageOutputs(transaction, sources)
            );

            // Then: the plan refuses before any contained member opens or stages
            Assert.Equal(ArtifactWriteException.OutputSetMismatch, error.Code);
            Assert.Equal(0, state.OpenCount);
            Assert.Equal(1, state.DisposeCount);
            Assert.Empty(Directory.EnumerateFiles(directory));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private static ArtifactPublicationPlan OptimizerPlan(string directory)
    {
        return ArtifactPublicationTestContext.CreatePlan(
            directory,
            "descriptor",
            "state_tensorpack",
            "neuron_reset_generation_ledger"
        );
    }

    private sealed class CancelingDescriptorStageSet : IOptimizerArtifactStageSet, IDisposable
    {
        private readonly RunnerOptimizerArtifactStageSet inner = new();

        internal string StagingDirectory => inner.StagingDirectory;

        internal bool WasAborted { get; private set; }

        public IOptimizerBoundedByteSink BeginExact(OptimizerArtifactMember member, ulong byteCount)
        {
            return member == OptimizerArtifactMember.Descriptor
                ? throw new OperationCanceledException("Injected descriptor cancellation.")
                : inner.BeginExact(member, byteCount);
        }

        public IOptimizerOwnedBoundedByteSource Reopen(OptimizerArtifactMember member)
        {
            return inner.Reopen(member);
        }

        public PayloadIdentity Seal(OptimizerArtifactMember member)
        {
            return inner.Seal(member);
        }

        public void Complete()
        {
            inner.Complete();
        }

        public void Abort()
        {
            WasAborted = true;
            inner.Abort();
        }

        public void Dispose()
        {
            inner.Dispose();
        }
    }

    private sealed class CancelingSource(ulong byteCount) : IOptimizerBoundedByteSource, IDisposable
    {
        public ulong ByteCount { get; } = byteCount;

        internal bool WasDisposed { get; private set; }

        public Stream OpenSource()
        {
            throw new OperationCanceledException("Injected source cancellation.");
        }

        public void Dispose()
        {
            WasDisposed = true;
        }
    }

    private sealed class CountingDisposableSource(ulong byteCount) : IOptimizerBoundedByteSource, IDisposable
    {
        public ulong ByteCount { get; } = byteCount;

        internal int DisposeCount { get; private set; }

        internal int OpenCount { get; private set; }

        public Stream OpenSource()
        {
            OpenCount++;
            throw new IOException("Changed-extent source must not be opened.");
        }

        public void Dispose()
        {
            DisposeCount++;
        }
    }
}
