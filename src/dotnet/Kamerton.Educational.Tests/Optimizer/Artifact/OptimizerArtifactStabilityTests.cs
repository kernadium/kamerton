using System;
using System.IO;
using System.Text;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Tests.Optimizer.State;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Artifact;

/// <summary>Verifies fresh optimizer-member readers cannot change between bounded passes.</summary>
public sealed class OptimizerArtifactStabilityTests
{
    /// <summary>Verifies state mutation after authentication cannot reach semantic adoption.</summary>
    [Fact]
    public void ShouldRefuseWhenStateTensorPackChangesOnSemanticPass()
    {
        // Given: a valid authenticated state file followed by same-size changed bytes
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        OptimizerStateArtifactPayloads payloads = context.Dump();
        byte[] first = payloads.StateTensorPackBytes.ToArray();
        byte[] changed = (byte[])first.Clone();
        changed[^1] ^= 1;
        SequencedOptimizerArtifactSource state = new(first, changed);
        OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Open(
            new OptimizerMemoryBoundedByteSource(payloads.DescriptorBytes),
            state,
            new OptimizerMemoryBoundedByteSource(payloads.NeuronResetGenerationLedgerBytes)
        );

        // When: the fresh semantic-reader pass no longer matches authenticated bytes
        _ = Assert.Throws<OptimizerException>(() =>
            OptimizerStateCodec.Load(
                context.Bindings,
                sources,
                checked((ulong)payloads.DescriptorBytes.Length),
                OptimizerStateArtifactCodec.Hash(payloads.DescriptorBytes)
            )
        );

        // Then: both independent readers were used and their owning source was consumed
        Assert.Equal(2, state.OpenCount);
        Assert.Equal(1, state.DisposeCount);
    }

    /// <summary>Verifies ledger mutation after identity hashing cannot reach validation.</summary>
    [Fact]
    public void ShouldRefuseWhenLedgerChangesOnCanonicalSemanticPass()
    {
        // Given: valid ledger bytes followed by a different valid-shaped same-size identity
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        OptimizerStateArtifactPayloads payloads = context.Dump();
        byte[] first = payloads.NeuronResetGenerationLedgerBytes.ToArray();
        byte[] changed = (byte[])first.Clone();
        int identityOffset = changed
            .AsSpan()
            .IndexOf(Encoding.ASCII.GetBytes(OptimizerStateCodecTestContext.InitializationSha256));
        Assert.True(identityOffset >= 0);
        changed[identityOffset] = changed[identityOffset] == (byte)'a' ? (byte)'b' : (byte)'a';
        SequencedOptimizerArtifactSource ledger = new(first, changed);
        OptimizerStateArtifactSources sources = OptimizerStateArtifactSources.Open(
            new OptimizerMemoryBoundedByteSource(payloads.DescriptorBytes),
            new OptimizerMemoryBoundedByteSource(payloads.StateTensorPackBytes),
            ledger
        );

        // When: canonical parsing completes against a fresh changed reader
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateCodec.Load(
                context.Bindings,
                sources,
                checked((ulong)payloads.DescriptorBytes.Length),
                OptimizerStateArtifactCodec.Hash(payloads.DescriptorBytes)
            )
        );

        // Then: the second-pass identity mismatch refuses and closes the composite
        Assert.Contains("SHA-256", error.Message, StringComparison.Ordinal);
        Assert.Equal(2, ledger.OpenCount);
        Assert.Equal(1, ledger.DisposeCount);
    }
}

/// <summary>Test source returning one same-size member payload per fresh open.</summary>
internal sealed class SequencedOptimizerArtifactSource(params byte[][] payloads)
    : IOptimizerBoundedByteSource,
        IDisposable
{
    private bool disposed;

    public ulong ByteCount => checked((ulong)payloads[0].LongLength);

    internal int DisposeCount { get; private set; }

    internal int OpenCount { get; private set; }

    public Stream OpenSource()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        int index = Math.Min(OpenCount++, payloads.Length - 1);
        return new MemoryStream(payloads[index], writable: false);
    }

    public void Dispose()
    {
        disposed = true;
        DisposeCount++;
    }
}
