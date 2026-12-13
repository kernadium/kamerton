using System;
using System.Buffers.Binary;
using System.IO;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.EngineState;

/// <summary>Verifies the private engine-state stream keeps its transfer, extent and disposal boundaries.</summary>
public sealed class EngineStateWriteStreamTests
{
    /// <summary>Private stream decoding preserves raw words and sentinel tails after every transfer boundary.</summary>
    [Theory]
    [InlineData(1, Label = "single-byte-transfers")]
    [InlineData(2, Label = "half-lane-transfers")]
    [InlineData(3, Label = "unaligned-short-transfers")]
    [InlineData(4, Label = "complete-lane-transfers")]
    [InlineData(5, Label = "lane-and-tail-transfers")]
    [InlineData(7, Label = "cross-lane-transfers")]
    [InlineData(16, Label = "four-lane-transfers")]
    [InlineData(32, Label = "whole-payload-transfer")]
    public void ShouldPreserveIntermediateBitsWhenPrivateEngineStateArrivesInChunks(int chunkSize)
    {
        // Given: Literal signed zero, subnormal, NaN payloads, infinity and a one-byte sentinel-backed tail.
        byte[] payload = Convert.FromHexString("00000080010000004523c17f4523817f0000807f42");
        float[] destination = new float[6];
        Array.Fill(destination, BitConverter.UInt32BitsToSingle(0xAABB_CCDDU));
        byte[] expected = new byte[destination.Length * sizeof(float)];
        for (int lane = 0; lane < destination.Length; lane++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(expected.AsSpan(lane * sizeof(float)), 0xAABB_CCDDU);
        }
        using TensorPackBinary32WriteStream stream = new(destination, (ulong)payload.Length, "Engine-state");
        for (int offset = 0; offset < payload.Length; offset += chunkSize)
        {
            int count = Math.Min(chunkSize, payload.Length - offset);
            payload.AsSpan(offset, count).CopyTo(expected.AsSpan(offset));
            // When: The private stream receives the next range followed by an empty no-op write.
            stream.Write(payload.AsSpan(offset, count));
            stream.Write([]);
            // Then: Every complete or partial word equals the independent byte image after this transfer.
            Assert.Equal(offset + count, stream.Position);
            for (int lane = 0; lane < destination.Length; lane++)
            {
                Assert.Equal(
                    BinaryPrimitives.ReadUInt32LittleEndian(expected.AsSpan(lane * sizeof(float))),
                    BitConverter.SingleToUInt32Bits(destination[lane])
                );
            }
        }
    }

    /// <summary>
    /// A whole lane beyond the declared extent is rejected before decoding, leaving position and bytes.
    /// </summary>
    [Fact]
    public void ShouldRejectBeforeDecodingWhenWriteWouldExceedDeclaredExtent()
    {
        // Given: One declared lane has received only its low byte into a private zero-filled destination.
        (TensorPackBinary32WriteStream stream, float[] destination) = CreateStreamWithLowByteReceived();

        // When: Another whole lane would exceed the three remaining declared bytes.
        IOException overrun = Assert.Throws<IOException>(() => stream.Write("abcd"u8));

        // Then: Rejection precedes decoding and leaves both the position and received low byte unchanged.
        Assert.Equal("Engine-state record exceeds its declared payload extent.", overrun.Message);
        Assert.Equal(1, stream.Position);
        Assert.Equal(0x0000_003FU, BitConverter.SingleToUInt32Bits(destination[0]));
    }

    /// <summary>Disposal detects the incomplete lane, closes the stream once and keeps the partial bytes.</summary>
    [Fact]
    public void ShouldCloseOnceKeepingPartialBytesWhenDisposalDetectsIncompleteLane()
    {
        // Given: One declared lane has received only its low byte into a private zero-filled destination.
        (TensorPackBinary32WriteStream stream, float[] destination) = CreateStreamWithLowByteReceived();

        // When: Disposal detects the still-incomplete declared lane.
        IOException underrun = Assert.Throws<IOException>(stream.Dispose);

        // Then: It closes once and keeps the partial bytes; a second disposal does not throw.
        Assert.Equal("Engine-state record ended before its declared payload extent.", underrun.Message);
        Assert.False(stream.CanWrite);
        Assert.Equal(0x0000_003FU, BitConverter.SingleToUInt32Bits(destination[0]));
        stream.Dispose();
    }

    /// <summary>A disposed incomplete stream keeps its disposed and byte-array null boundaries.</summary>
    [Fact]
    public void ShouldKeepDisposedAndNullBoundariesWhenIncompleteStreamIsDisposed()
    {
        // Given: An incomplete stream whose disposal has already reported the missing bytes.
        (TensorPackBinary32WriteStream stream, float[] destination) = CreateStreamWithLowByteReceived();
        _ = Assert.Throws<IOException>(stream.Dispose);

        // When: A write is attempted on the disposed stream, and a null byte array is passed to it.
        ObjectDisposedException disposed = Assert.Throws<ObjectDisposedException>(() => stream.Write([]));
        ArgumentNullException nullBuffer = Assert.Throws<ArgumentNullException>(() => stream.Write(null!, 0, 0));

        // Then: Both boundaries are reported and the partial bytes stay.
        Assert.NotNull(disposed);
        Assert.Equal("buffer", nullBuffer.ParamName);
        Assert.Equal(0x0000_003FU, BitConverter.SingleToUInt32Bits(destination[0]));
    }

    private static (TensorPackBinary32WriteStream Stream, float[] Destination) CreateStreamWithLowByteReceived()
    {
        float[] destination = new float[1];
        TensorPackBinary32WriteStream stream = new(destination, sizeof(float), "Engine-state");
        stream.Write([0x3F]);
        return (stream, destination);
    }
}
