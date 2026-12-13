using System;
using System.IO;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Tests.Optimizer.State;
using Kamerton.RunnerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Artifact;

/// <summary>Verifies optimizer artifact storage and source ownership across terminal paths.</summary>
public sealed class OptimizerArtifactLifecycleTests
{
    /// <summary>The nonpersisted closed member contract has the same fixed slot order in both adapters.</summary>
    [Theory]
    [InlineData((int)OptimizerArtifactMember.Descriptor, 0, Label = "descriptor-slot")]
    [InlineData((int)OptimizerArtifactMember.StateTensorPack, 1, Label = "state-tensorpack-slot")]
    [InlineData((int)OptimizerArtifactMember.NeuronResetGenerationLedger, 2, Label = "generation-ledger-slot")]
    public void ShouldKeepSlotIndexWhenOptimizerArtifactMemberIsKnown(int memberValue, int expectedIndex)
    {
        // Given: The three nonpersisted members in the existing closed artifact-stage contract.
        // When: Shared request mechanics selects the same array slot used by both adapters.
        int index = OptimizerArtifactMemberContract.GetIndex((OptimizerArtifactMember)memberValue);
        // Then: Slot order is unchanged; this lookup control does not exercise storage ownership.
        Assert.Equal(expectedIndex, index);
    }

    /// <summary>Unknown enum values retain the same typed bound failure and parameter identity.</summary>
    [Theory]
    [InlineData(-1, Label = "below-closed-members")]
    [InlineData(3, Label = "above-closed-members")]
    public void ShouldKeepMemberFailureWhenOptimizerArtifactSlotIsOutsideClosedSet(int memberValue)
    {
        // Given: An adjacent enum value outside the exact three-member contract.
        // When: The shared slot lookup rejects it before indexing an adapter's array.
        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(() =>
            OptimizerArtifactMemberContract.GetIndex((OptimizerArtifactMember)memberValue)
        );
        // Then: The existing bound exception keeps its member name and domain explanation.
        Assert.Equal("member", error.ParamName);
        Assert.StartsWith(
            "Optimizer artifact member is outside the closed set.",
            error.Message,
            StringComparison.Ordinal
        );
    }

    /// <summary>A staged member lookup returns the same owner object, not a copy or a storage wrapper.</summary>
    [Fact]
    public void ShouldReturnSameMemberWhenOptimizerArtifactSlotWasStaged()
    {
        // Given: One caller-owned array with exactly its state TensorPack slot populated.
        object expected = new();
        object?[] members = [null, expected, null];
        // When: The common lookup checks the existing closed member position.
        object actual = OptimizerArtifactMemberContract.RequireStagedMember(
            members,
            OptimizerArtifactMember.StateTensorPack
        );
        // Then: It borrows that same object and leaves the owning array unchanged.
        Assert.Same(expected, actual);
        Assert.Same(expected, members[1]);
        Assert.Null(members[0]);
        Assert.Null(members[2]);
    }

    /// <summary>Missing members keep their existing guard instead of escaping as a null storage object.</summary>
    [Theory]
    [InlineData((int)OptimizerArtifactMember.Descriptor, Label = "missing-descriptor")]
    [InlineData((int)OptimizerArtifactMember.StateTensorPack, Label = "missing-state")]
    [InlineData((int)OptimizerArtifactMember.NeuronResetGenerationLedger, Label = "missing-ledger")]
    public void ShouldKeepStagingFailureWhenOptimizerArtifactMemberIsMissing(int memberValue)
    {
        // Given: The caller's three-slot array has not staged the selected member.
        object?[] members = new object?[OptimizerArtifactMemberContract.MemberCount];
        // When: The common lookup inspects that closed slot.
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() =>
            OptimizerArtifactMemberContract.RequireStagedMember(members, (OptimizerArtifactMember)memberValue)
        );
        // Then: The same storage-lifetime explanation is reported before any source is returned.
        Assert.Equal("Optimizer artifact member has not been staged.", error.Message);
    }

    /// <summary>Open-stage checking remains a stateless guard over the flags owned by each adapter.</summary>
    [Theory]
    [InlineData(false, false, false, Label = "open")]
    [InlineData(true, false, true, Label = "aborted")]
    [InlineData(false, true, true, Label = "completed")]
    [InlineData(true, true, true, Label = "both-terminal-flags")]
    public void ShouldRejectTerminalFlagsWhenOptimizerArtifactStageMustBeOpen(
        bool aborted,
        bool completed,
        bool terminal
    )
    {
        // Given: Explicit owner flags, with no shared ownership or storage-lifetime mutation.
        // When: The common guard checks whether the owner's stage is still open.
        Exception? error = Record.Exception(() => OptimizerArtifactMemberContract.RequireOpen(aborted, completed));
        // Then: Only an open stage passes; every terminal combination preserves the existing error.
        if (terminal)
        {
            InvalidOperationException invalid = Assert.IsType<InvalidOperationException>(error);
            Assert.Equal("Optimizer artifact stage set is already terminal.", invalid.Message);
        }
        else
        {
            Assert.Null(error);
        }
    }

    /// <summary>
    /// Both actual adapters reject terminal state before considering an invalid member or byte extent.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "tiny-adapter")]
    [InlineData(true, Label = "filesystem-adapter")]
    public void ShouldKeepTerminalGuardFirstWhenAbortedArtifactStageReceivesInvalidMember(bool filesystem)
    {
        // Given: An actual adapter has already aborted its own private stage.
        using IDisposable owner = filesystem
            ? new RunnerOptimizerArtifactStageSet()
            : new OptimizerTinyArtifactStageSet();
        IOptimizerArtifactStageSet stage = (IOptimizerArtifactStageSet)owner;
        stage.Abort();
        // When: Both the member enum and extent are invalid as well.
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() =>
            stage.BeginExact((OptimizerArtifactMember)(-1), 0)
        );
        // Then: The existing terminal guard wins before closed-member or extent validation.
        Assert.Equal("Optimizer artifact stage set is already terminal.", error.Message);
    }

    /// <summary>Both native checkpoint adapters lend consuming codecs the same nonowning bounded ports.</summary>
    [Fact]
    public void ShouldRetainOwnerBytesWhenBorrowedCodecSourcesAreConsumed()
    {
        // Given: An owned physical stage and its exact existing descriptor/state/ledger bytes.
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        using RunnerOptimizerArtifactStageSet stage = new();
        OptimizerStateArtifactSources sources = OptimizerStateCodec.Dump(context.Bindings, context.Candidate, stage);
        OptimizerStateArtifactPayloads expected = OptimizerStateArtifactPayloads.FromSources(sources);
        using (sources)
        {
            // When: The consuming optimizer codec loads two independent borrowed containers.
            for (int attempt = 0; attempt < 2; attempt++)
            {
                using OptimizerStateArtifactSources borrowed = sources.Borrow();
                _ = OptimizerStateCodec.Load(
                    context.Bindings,
                    borrowed,
                    checked((ulong)expected.DescriptorBytes.Length),
                    PayloadIdentity.Create(expected.DescriptorBytes).Sha256
                );
            }

            // Then: Descriptor capture and private storage leases remain unchanged until their real owner disposes.
            OptimizerStateArtifactPayloads actual = OptimizerStateArtifactPayloads.FromSources(sources);
            Assert.Equal(expected.DescriptorBytes.ToArray(), actual.DescriptorBytes.ToArray());
            Assert.Equal(expected.StateTensorPackBytes.ToArray(), actual.StateTensorPackBytes.ToArray());
            Assert.Equal(
                expected.NeuronResetGenerationLedgerBytes.ToArray(),
                actual.NeuronResetGenerationLedgerBytes.ToArray()
            );
        }

        Assert.Throws<ObjectDisposedException>(sources.Borrow);
        Assert.False(Directory.Exists(stage.StagingDirectory));
    }

    /// <summary>Verifies result leases outlive Complete and remove storage when consumed.</summary>
    [Fact]
    public void ShouldRetainCompletedStageWhenResultSourcesRemainUndisposed()
    {
        // Given: a completed filesystem stage whose owner lease was transferred to its sources
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        using RunnerOptimizerArtifactStageSet stageSet = new();
        string stagingDirectory = stageSet.StagingDirectory;

        // When: completion closes the stage API while one result source remains readable
        using (
            OptimizerStateArtifactSources sources = OptimizerStateCodec.Dump(
                context.Bindings,
                context.Candidate,
                stageSet
            )
        )
        {
            Assert.True(Directory.Exists(stagingDirectory));
            _ = Assert.Throws<InvalidOperationException>(stageSet.Abort);
            _ = Assert.Throws<InvalidOperationException>(() =>
                stageSet.Reopen(OptimizerArtifactMember.StateTensorPack)
            );
            using Stream state = sources.StateTensorPackSource.OpenSource();
            Assert.NotEqual(-1, state.ReadByte());
        }

        // Then: the final source disposal releases all private files and the directory
        Assert.False(Directory.Exists(stagingDirectory));
    }

    /// <summary>Verifies all acquired sources are released when composite construction refuses.</summary>
    [Fact]
    public void ShouldDisposeBothStageLeasesWhenOneReturnedExtentIsInvalid()
    {
        // Given: a hostile stage returning two disposable zero-length member sources
        TrackingSource state = new(byteCount: 0);
        TrackingSource ledger = new(byteCount: 0);
        InvalidSourceStageSet stageSet = new(state, ledger);

        // When: the optimizer refuses to construct its nonempty exact source set
        _ = Assert.Throws<OptimizerException>(() => OptimizerStateArtifactSources.FromStageSet(stageSet, [1]));

        // Then: neither already-acquired private source lease is abandoned
        Assert.Equal(1, state.DisposeCount);
        Assert.Equal(1, ledger.DisposeCount);
    }

    /// <summary>Verifies descriptor capture closes its origin and remains stable thereafter.</summary>
    [Fact]
    public void ShouldOwnResidentDescriptorWhenMutableOriginIsClosed()
    {
        // Given: a descriptor source configured to change on a hypothetical second open
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        OptimizerStateArtifactPayloads payloads = context.Dump();
        byte[] expected = payloads.DescriptorBytes.ToArray();
        byte[] changed = (byte[])expected.Clone();
        changed[^1] ^= 1;
        SequencedOptimizerArtifactSource descriptor = new(expected, changed);
        using OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Open(
            descriptor,
            new OptimizerMemoryBoundedByteSource(payloads.StateTensorPackBytes),
            new OptimizerMemoryBoundedByteSource(payloads.NeuronResetGenerationLedgerBytes)
        );

        // When: the bounded in-memory adapter captures the composite later
        OptimizerStateArtifactPayloads captured = OptimizerStateArtifactPayloads.FromSources(sources);

        // Then: it observes only the authenticated resident descriptor and origin is closed
        Assert.Equal(expected, captured.DescriptorBytes.ToArray());
        Assert.Equal(1, descriptor.OpenCount);
        Assert.Equal(1, descriptor.DisposeCount);
    }

    /// <summary>Verifies completion and result-lease cleanup failures retain both causes.</summary>
    [Fact]
    public void ShouldPreserveCompletionFailureWhenResultSourceCleanupAlsoFails()
    {
        // Given: a valid runner stage that fails Complete and one final lease disposal
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        using CompletionFailureStageSet stageSet = new();

        // When: dump reaches completion after all three private members authenticate
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateCodec.Dump(context.Bindings, context.Candidate, stageSet)
        );

        // Then: the result names both failures and still aborts the underlying private stage
        AggregateException causes = Assert.IsType<AggregateException>(error.InnerException);
        Assert.Contains("Injected completion", causes.InnerExceptions[0].Message, StringComparison.Ordinal);
        Assert.Contains("Injected lease cleanup", causes.InnerExceptions[1].ToString(), StringComparison.Ordinal);
        Assert.True(stageSet.WasAborted);
        Assert.False(Directory.Exists(stageSet.StagingDirectory));
    }

    private sealed class InvalidSourceStageSet(TrackingSource state, TrackingSource ledger) : IOptimizerArtifactStageSet
    {
        public IOptimizerBoundedByteSink BeginExact(OptimizerArtifactMember member, ulong byteCount)
        {
            throw new NotSupportedException();
        }

        public IOptimizerOwnedBoundedByteSource Reopen(OptimizerArtifactMember member)
        {
            return member switch
            {
                OptimizerArtifactMember.StateTensorPack => state,
                OptimizerArtifactMember.NeuronResetGenerationLedger => ledger,
                _ => throw new NotSupportedException(),
            };
        }

        public PayloadIdentity Seal(OptimizerArtifactMember member)
        {
            throw new NotSupportedException();
        }

        public void Complete()
        {
            throw new NotSupportedException();
        }

        public void Abort() { }
    }

    private sealed class CompletionFailureStageSet : IOptimizerArtifactStageSet, IDisposable
    {
        private readonly RunnerOptimizerArtifactStageSet inner = new();
        private int ledgerReopenCount;

        internal string StagingDirectory => inner.StagingDirectory;

        internal bool WasAborted { get; private set; }

        public IOptimizerBoundedByteSink BeginExact(OptimizerArtifactMember member, ulong byteCount)
        {
            return inner.BeginExact(member, byteCount);
        }

        public IOptimizerOwnedBoundedByteSource Reopen(OptimizerArtifactMember member)
        {
            IOptimizerOwnedBoundedByteSource source = inner.Reopen(member);
            return member == OptimizerArtifactMember.NeuronResetGenerationLedger && ++ledgerReopenCount == 2
                ? new DisposeFailureSource(source)
                : source;
        }

        public PayloadIdentity Seal(OptimizerArtifactMember member)
        {
            return inner.Seal(member);
        }

        public void Complete()
        {
            throw new IOException("Injected completion failure.");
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

    private sealed class DisposeFailureSource(IOptimizerOwnedBoundedByteSource inner) : IOptimizerOwnedBoundedByteSource
    {
        public ulong ByteCount => inner.ByteCount;

        public Stream OpenSource()
        {
            return inner.OpenSource();
        }

        public void Dispose()
        {
            inner.Dispose();
            throw new IOException("Injected lease cleanup failure.");
        }
    }

    private sealed class TrackingSource(ulong byteCount) : IOptimizerOwnedBoundedByteSource
    {
        public ulong ByteCount { get; } = byteCount;

        internal int DisposeCount { get; private set; }

        public Stream OpenSource()
        {
            return new MemoryStream();
        }

        public void Dispose()
        {
            DisposeCount++;
        }
    }
}
