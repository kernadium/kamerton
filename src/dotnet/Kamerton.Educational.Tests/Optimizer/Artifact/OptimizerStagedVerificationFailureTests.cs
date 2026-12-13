using System;
using System.IO;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Tests.Optimizer.State;
using Kamerton.RunnerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Artifact;

/// <summary>Verifies optimizer staged TensorPack verification failures release private storage cleanly.</summary>
public sealed class OptimizerStagedVerificationFailureTests
{
    private const string MismatchedIdentitySha256 = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd";

    /// <summary>Verifies verification faults abort private files and retain the correct cause.</summary>
    /// <param name="failure">The source-open or sealed-identity failure at verification.</param>
    [Theory]
    [InlineData("open", Label = "verification-open-failure")]
    [InlineData("identity", Label = "sealed-identity-mismatch")]
    public void ShouldRemovePrivateStorageWhenStagedVerificationFails(string failure)
    {
        // Given: A real private filesystem stage that refuses one verification operation.
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        using RefusingStage stage = new(failure);

        // When: Dump writes its state and reaches the refusing verification boundary.
        Exception? error = Record.Exception(() => OptimizerStateCodec.Dump(context.Bindings, context.Candidate, stage));

        // Then: The precise refusal survives and acquired storage cannot leak or be published.
        if (failure == "open")
        {
            Assert.Equal("Injected verification open failure.", Assert.IsType<IOException>(error).Message);
        }
        else
        {
            Assert.IsType<OptimizerException>(error);
        }
        Assert.NotNull(stage.Source);
        Assert.Equal(1, stage.Source.DisposeCount);
        Assert.True(stage.AbortCount > 0);
        Assert.False(Directory.Exists(stage.DirectoryPath));
        Assert.Equal(0UL, context.Candidate.OptimizerState.CohortAges.UpdateCount);
    }

    private sealed class TrackingSource(IOptimizerOwnedBoundedByteSource inner, bool failOpen)
        : IOptimizerOwnedBoundedByteSource
    {
        public ulong ByteCount => inner.ByteCount;

        internal int DisposeCount { get; private set; }

        public Stream OpenSource()
        {
            return failOpen ? throw new IOException("Injected verification open failure.") : inner.OpenSource();
        }

        public void Dispose()
        {
            DisposeCount++;
            inner.Dispose();
        }
    }

    private sealed class RefusingStage(string failure) : IOptimizerArtifactStageSet, IDisposable
    {
        private readonly RunnerOptimizerArtifactStageSet inner = new();

        internal string DirectoryPath => inner.StagingDirectory;

        internal int AbortCount { get; private set; }

        internal TrackingSource? Source { get; private set; }

        public IOptimizerBoundedByteSink BeginExact(OptimizerArtifactMember member, ulong byteCount)
        {
            return inner.BeginExact(member, byteCount);
        }

        public IOptimizerOwnedBoundedByteSource Reopen(OptimizerArtifactMember member)
        {
            Source = new TrackingSource(inner.Reopen(member), failOpen: failure == "open");
            return Source;
        }

        public PayloadIdentity Seal(OptimizerArtifactMember member)
        {
            PayloadIdentity identity = inner.Seal(member);
            return failure == "identity" ? new PayloadIdentity(identity.ByteCount, MismatchedIdentitySha256) : identity;
        }

        public void Complete()
        {
            inner.Complete();
        }

        public void Abort()
        {
            AbortCount++;
            inner.Abort();
        }

        public void Dispose()
        {
            inner.Dispose();
        }
    }
}
