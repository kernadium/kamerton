using System;
using System.IO;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Tests.Optimizer.State;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.EngineState;

/// <summary>Verifies disposal contracts across bounded read streams.</summary>
public sealed class BoundedReadStreamDisposalTests
{
    /// <summary>Streams that do not enforce disposal keep CanRead and subsequent reads after Dispose.</summary>
    [Fact]
    public void ShouldPreserveReadsAfterDisposeWhenStreamDoesNotEnforceDisposal()
    {
        // Given: one parameter payload stream and one optimizer-state payload stream over valid data.
        TensorView tensor = TensorView.CopyFrom<float>([1.5F], new TensorShape([1]), ElementDType.Binary32);
        ParameterRegistryPayloadReadStream parameterStream = new(tensor, sizeof(float));
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        ITensorPackRecordSource optimizerSource = OptimizerStateRecordSources.Create(
            context.ParameterPlan,
            context.Candidate.OptimizerState
        )[0];
        Stream optimizerStream = optimizerSource.OpenPayloadSource();
        byte[] parameterBuffer = new byte[sizeof(float)];
        byte[] optimizerBuffer = new byte[Math.Min(4, checked((int)optimizerSource.PayloadByteCount))];

        // When: both streams are disposed and then queried with empty and non-empty reads.
        parameterStream.Dispose();
        optimizerStream.Dispose();
        int emptyParameterRead = parameterStream.Read([]);
        int parameterRead = parameterStream.Read(parameterBuffer);
        int emptyOptimizerRead = optimizerStream.Read([]);
        int optimizerRead = optimizerStream.Read(optimizerBuffer);

        // Then: both streams remain readable and yield their declared bytes.
        Assert.True(parameterStream.CanRead);
        Assert.Equal(0, emptyParameterRead);
        Assert.Equal(sizeof(float), parameterRead);
        Assert.Equal(BitConverter.GetBytes(1.5F), parameterBuffer);
        Assert.True(optimizerStream.CanRead);
        Assert.Equal(0, emptyOptimizerRead);
        Assert.Equal(optimizerBuffer.Length, optimizerRead);
    }

    /// <summary>Enforced read streams report CanRead false and reject reads and flush after Dispose.</summary>
    [Fact]
    public void ShouldRejectReadsAndFlushWhenEnforcedReadStreamIsDisposed()
    {
        // Given: one disposal-enforcing binary32 array read stream.
        NeuronResetBinary32ArrayReadStream stream = new([1.5F], sizeof(float));
        byte[] buffer = new byte[sizeof(float)];

        // When: the stream is disposed.
        stream.Dispose();

        // Then: CanRead is false and empty reads, non-empty reads, and Flush all throw ObjectDisposedException.
        Assert.False(stream.CanRead);
        _ = Assert.Throws<ObjectDisposedException>(() => stream.Read([]));
        _ = Assert.Throws<ObjectDisposedException>(() => stream.Read(buffer));
        _ = Assert.Throws<ObjectDisposedException>(stream.Flush);
    }

    /// <summary>Verifies a bounded read stream cannot be mutated or repositioned.</summary>
    [Fact]
    public void ShouldRemainReadOnlyWhenPayloadStreamMutationIsAttempted()
    {
        // Given: A read-only forward bounded stream over immutable binary32 storage.
        float value = BitConverter.UInt32BitsToSingle(0x7FC12345);
        using Stream stream = new NeuronResetBinary32ArrayReadStream([value], sizeof(float));

        // When: A consumer attempts each unsupported mutation or seek operation.
        Assert.Throws<NotSupportedException>(() => _ = stream.Length);
        Assert.Throws<NotSupportedException>(() => stream.Position = 1);
        Assert.Throws<NotSupportedException>(() => stream.Seek(1, SeekOrigin.Begin));
        Assert.Throws<NotSupportedException>(() => stream.SetLength(1));
        Assert.Throws<NotSupportedException>(() => stream.Write([0], 0, 1));
        stream.Flush();

        // Then: The stream remains read-only, non-seekable, and positioned at its original start.
        Assert.False(stream.CanSeek);
        Assert.False(stream.CanWrite);
        Assert.True(stream.CanRead);
        Assert.Equal(0, stream.Position);
        Assert.Equal(0x45, stream.ReadByte());
    }

    /// <summary>Verifies invalid caller buffers do not consume any source bytes.</summary>
    [Fact]
    public void ShouldPreservePositionWhenInvalidReadBufferIsRejected()
    {
        // Given: A bounded read stream with its first byte already consumed.
        float value = BitConverter.UInt32BitsToSingle(0x7FC12345);
        using Stream stream = new NeuronResetBinary32ArrayReadStream([value], sizeof(float));
        Assert.Equal(0x45, stream.ReadByte());

        // When: A caller supplies a null buffer or an extent outside its buffer.
        Assert.Throws<ArgumentNullException>(() => stream.Read(null!, 0, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => stream.Read(new byte[1], 1, 1));

        // Then: The next readable byte and position are unchanged by both refusals.
        Assert.Equal(1, stream.Position);
        Assert.Equal(0x23, stream.ReadByte());
    }
}
