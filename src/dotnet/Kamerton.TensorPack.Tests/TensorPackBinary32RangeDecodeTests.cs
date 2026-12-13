using System;
using System.Buffers.Binary;
using Xunit;

namespace Kamerton.TensorPack.Tests;

/// <summary>Verifies bit-exact range decoding across arbitrary transfer boundaries.</summary>
public sealed class WhenBinary32RangesAreDecoded
{
    private static readonly byte[] Wire = Convert.FromHexString(
        "000000000000008001000000010000800000800000008080" + "0000807f000080ff4523c17f4523817f4523c1ff0000803f"
    );
    private const uint SentinelBits = 0xA5A5_5A5AU;

    /// <summary>Preserves every literal bit and every byte outside an arbitrary range.</summary>
    /// <param name="offset">The byte offset of the transfer within the destination.</param>
    [Theory]
    [InlineData(0, Label = "aligned")]
    [InlineData(1, Label = "one-byte-head")]
    [InlineData(2, Label = "two-byte-head")]
    [InlineData(3, Label = "three-byte-head")]
    public void ShouldPreserveEveryBitWhenAllRangeLengthsStartAtEachLaneOffset(int offset)
    {
        // Given: Independent words including signed zeros, subnormals, infinities and both NaN kinds
        for (int length = 0; length <= Wire.Length - offset; length++)
        {
            float[] actual = Sentinels();
            byte[] expected = SentinelBytes();
            Wire.AsSpan(offset, length).CopyTo(expected.AsSpan(offset));

            // When: A single range contains any combination of head, complete words and tail
            TensorPackRecordPayload.DecodeBinary32(actual, checked((ulong)offset), Wire.AsSpan(offset, length));

            // Then: Every resulting word matches the literal byte image, including untouched bytes
            AssertWords(expected, actual);
        }
    }

    /// <summary>Transfer chunking changes neither complete lanes nor intermediate partial-lane bits.</summary>
    /// <param name="chunkSize">The bounded read size, including sizes smaller and larger than a lane.</param>
    [Theory]
    [InlineData(1, Label = "one-byte")]
    [InlineData(2, Label = "two-bytes")]
    [InlineData(3, Label = "three-bytes")]
    [InlineData(4, Label = "one-lane")]
    [InlineData(5, Label = "lane-and-byte")]
    [InlineData(7, Label = "cross-lane")]
    [InlineData(16, Label = "four-lanes")]
    [InlineData(49, Label = "whole-payload")]
    public void ShouldMatchEveryIntermediateWordWhenPayloadArrivesInChunks(int chunkSize)
    {
        // Given: A sentinel-backed destination and an independent byte image
        float[] actual = Sentinels();
        byte[] expected = SentinelBytes();

        // When: Every transfer is decoded at its real cumulative byte offset
        for (int offset = 0; offset < Wire.Length; offset += chunkSize)
        {
            int length = Math.Min(chunkSize, Wire.Length - offset);
            ReadOnlySpan<byte> chunk = Wire.AsSpan(offset, length);
            chunk.CopyTo(expected.AsSpan(offset));
            TensorPackRecordPayload.DecodeBinary32(actual, checked((ulong)offset), chunk);

            // Then: Partial words as well as final signed-zero and NaN payload bits remain exact
            AssertWords(expected, actual);
        }
    }

    /// <summary>An empty transfer remains a no-op even when its unused offset is outside storage.</summary>
    [Fact]
    public void ShouldLeaveBitsUntouchedWhenAnEmptyRangeHasAnUnusedOffset()
    {
        // Given: The same sentinel words and an empty source
        float[] actual = Sentinels();

        // When: No byte is supplied, including at an offset that cannot name a destination lane
        TensorPackRecordPayload.DecodeBinary32(actual, ulong.MaxValue, []);

        // Then: No offset conversion or destination write is performed
        AssertWords(SentinelBytes(), actual);
    }

    private static float[] Sentinels()
    {
        float[] values = new float[Wire.Length / sizeof(float)];
        Array.Fill(values, BitConverter.UInt32BitsToSingle(SentinelBits));
        return values;
    }

    private static byte[] SentinelBytes()
    {
        byte[] bytes = new byte[Wire.Length];
        for (int offset = 0; offset < bytes.Length; offset += sizeof(float))
        {
            BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(offset), SentinelBits);
        }

        return bytes;
    }

    private static void AssertWords(ReadOnlySpan<byte> expected, float[] actual)
    {
        for (int index = 0; index < actual.Length; index++)
        {
            Assert.Equal(
                BinaryPrimitives.ReadUInt32LittleEndian(expected[(index * sizeof(float))..]),
                BitConverter.SingleToUInt32Bits(actual[index])
            );
        }
    }
}
