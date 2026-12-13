using System;
using System.IO;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Artifact;

/// <summary>Verifies bounded artifact readers release every owned resource after refusal.</summary>
public sealed class WhenOptimizerArtifactSourcesRefuse
{
    /// <summary>Verifies invalid extents and incomplete descriptor streams release all members.</summary>
    /// <param name="mutation">The extent or physical stream disagreement.</param>
    [Theory]
    [InlineData("empty-descriptor", Label = "empty-descriptor")]
    [InlineData("oversized-descriptor", Label = "oversized-descriptor")]
    [InlineData("short-descriptor", Label = "short-descriptor")]
    [InlineData("long-descriptor", Label = "long-descriptor")]
    [InlineData("empty-state", Label = "empty-state")]
    [InlineData("empty-ledger", Label = "empty-ledger")]
    public void ShouldReleaseEverySourceWhenCompositeAdmissionRefuses(string mutation)
    {
        // Given: Three owned sources with one invalid extent or descriptor stream.
        ulong descriptorExtent = mutation switch
        {
            "empty-descriptor" => 0,
            "oversized-descriptor" => OptimizerStateArtifactCodec.MaximumBufferedDescriptorByteCount + 1,
            "short-descriptor" => 2,
            _ => 1,
        };
        TrackingSource descriptor = new(mutation == "long-descriptor" ? [1, 2] : [1], descriptorExtent);
        TrackingSource state = new([2], mutation == "empty-state" ? 0UL : 1UL);
        TrackingSource ledger = new([3], mutation == "empty-ledger" ? 0UL : 1UL);

        // When: The composite attempts to capture and authenticate its descriptor.
        Assert.Throws<OptimizerException>(() => OptimizerStateArtifactSources.Open(descriptor, state, ledger));

        // Then: Every caller-transferred lease closes, even if the descriptor was never opened.
        Assert.Equal(1, descriptor.DisposeCount);
        Assert.Equal(1, state.DisposeCount);
        Assert.Equal(1, ledger.DisposeCount);
        Assert.Equal(mutation is "empty-descriptor" or "oversized-descriptor" ? 0 : 1, descriptor.OpenCount);
        Assert.Equal(0, state.OpenCount);
        Assert.Equal(0, ledger.OpenCount);
    }

    /// <summary>Verifies source disposal faults retain the initiating refusal and release peers.</summary>
    [Fact]
    public void ShouldRetainBothCausesWhenRefusalCleanupAlsoFails()
    {
        // Given: A truncated descriptor and a state lease whose disposal fails.
        TrackingSource descriptor = new([1], byteCount: 2);
        TrackingSource state = new([2], byteCount: 1, failDispose: true);
        TrackingSource ledger = new([3], byteCount: 1);

        // When: Descriptor admission fails before cleanup encounters its independent failure.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateArtifactSources.Open(descriptor, state, ledger)
        );

        // Then: Both causes survive and the unaffected ledger lease is still released.
        AggregateException causes = Assert.IsType<AggregateException>(error.InnerException);
        Assert.IsType<OptimizerException>(causes.InnerExceptions[0]);
        Assert.IsType<IOException>(causes.InnerExceptions[1]);
        Assert.Equal(1, descriptor.DisposeCount);
        Assert.Equal(1, state.DisposeCount);
        Assert.Equal(1, ledger.DisposeCount);
    }

    /// <summary>Verifies descriptor ownership can alias a member without premature disposal.</summary>
    [Fact]
    public void ShouldReleaseAliasedSourceOnceWhenCompositeIsDisposedTwice()
    {
        // Given: One source intentionally providing descriptor and state bytes.
        TrackingSource descriptorAndState = new([1, 2], byteCount: 2);
        TrackingSource ledger = new([3], byteCount: 1);
        OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Open(
            descriptorAndState,
            descriptorAndState,
            ledger
        );

        // When: The state remains readable until composite disposal, which is repeated.
        Assert.Equal(0, descriptorAndState.DisposeCount);
        using (Stream reader = sources.StateTensorPackSource.OpenSource())
        {
            Assert.Equal(1, reader.ReadByte());
            Assert.Equal(2, reader.ReadByte());
            Assert.Equal(-1, reader.ReadByte());
        }
        sources.Dispose();
        sources.Dispose();

        // Then: The resident descriptor stays detached and each transferred source closes once.
        Assert.Equal([1, 2], sources.DescriptorBytes.ToArray());
        Assert.Equal(1, descriptorAndState.DisposeCount);
        Assert.Equal(1, ledger.DisposeCount);
    }

    /// <summary>Verifies verification leases release storage even when reader disposal fails.</summary>
    /// <param name="readerFails">Whether the private reader refuses disposal.</param>
    /// <param name="sourceFails">Whether the storage source refuses disposal.</param>
    [Theory]
    [InlineData(false, false, Label = "successful-cleanup")]
    [InlineData(true, false, Label = "reader-cleanup-failure")]
    [InlineData(false, true, Label = "source-cleanup-failure")]
    [InlineData(true, true, Label = "both-cleanup-failures")]
    public void ShouldReleaseExactlyOnceWhenVerificationLeaseCloses(bool readerFails, bool sourceFails)
    {
        // Given: A readable verification lease with independently failing owned resources.
        TrackingSource source = new([1, 2, 3], byteCount: 3, failDispose: sourceFails);
        DisposalStream reader = new(readerFails);
        int releases = 0;
        OptimizerBoundedByteSourceLeaseStream lease = new(reader, source, () => releases++);
        byte[] first = new byte[1];
        byte[] tail = new byte[2];

        // When: Both read overloads preserve bytes and cleanup crosses every failure combination.
        Assert.Equal(1, lease.Read(first, 0, 1));
        Assert.Equal(2, lease.Read(tail.AsSpan()));
        Assert.Equal([1], first);
        Assert.Equal([2, 3], tail);
        Exception? error = Record.Exception(lease.Dispose);
        lease.Dispose();

        // Then: Storage is released once, all failures remain classified, and reads stay closed.
        Assert.Equal(1, releases);
        Assert.Equal(1, source.DisposeCount);
        Assert.Equal(1, reader.DisposeCount);
        Assert.Throws<ObjectDisposedException>(() => lease.Read(first, 0, 1));
        Assert.Throws<ObjectDisposedException>(() => lease.Read(tail.AsSpan()));
        if (readerFails || sourceFails)
        {
            IOException failure = Assert.IsType<IOException>(error);
            if (readerFails && sourceFails)
            {
                Assert.Equal(2, Assert.IsType<AggregateException>(failure.InnerException).InnerExceptions.Count);
            }
            else
            {
                Assert.IsType<IOException>(failure.InnerException);
            }
        }
        else
        {
            Assert.Null(error);
        }
    }

    private sealed class TrackingSource(byte[] payload, ulong byteCount, bool failDispose = false)
        : IOptimizerBoundedByteSource,
            IDisposable
    {
        public ulong ByteCount { get; } = byteCount;

        internal int DisposeCount { get; private set; }

        internal int OpenCount { get; private set; }

        public Stream OpenSource()
        {
            OpenCount++;
            return new MemoryStream(payload, writable: false);
        }

        public void Dispose()
        {
            DisposeCount++;
            if (failDispose)
            {
                throw new IOException("Injected source cleanup failure.");
            }
        }
    }

    private sealed class DisposalStream(bool failDispose) : MemoryStream([1, 2, 3], writable: false)
    {
        internal int DisposeCount { get; private set; }

        protected override void Dispose(bool disposing)
        {
            DisposeCount++;
            base.Dispose(disposing);
            if (failDispose)
            {
                throw new IOException("Injected reader cleanup failure.");
            }
        }
    }
}
