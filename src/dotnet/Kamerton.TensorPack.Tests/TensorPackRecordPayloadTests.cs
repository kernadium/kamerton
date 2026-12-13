using System;
using Xunit;

namespace Kamerton.TensorPack.Tests;

/// <summary>Verifies exact scalar payload conversion independent of engine agreement.</summary>
public sealed class WhenTensorPackRecordPayloadsAreConverted
{
    private static readonly byte[] Binary32Wire = Convert.FromHexString("00000000000000804523c17f0000803f");

    private static readonly byte[] Unsigned64Wire = Convert.FromHexString("8877665544332211");

    /// <summary>Preserves signed zero and NaN payload bits through little-endian conversion.</summary>
    [Fact]
    public void ShouldPreserveExactBitsWhenBinary32PayloadIsRoundTripped()
    {
        // Given: Independently specified binary32 bit patterns and literal wire bytes
        float[] values =
        [
            BitConverter.Int32BitsToSingle(0x0000_0000),
            BitConverter.Int32BitsToSingle(unchecked((int)0x8000_0000U)),
            BitConverter.Int32BitsToSingle(0x7FC1_2345),
            BitConverter.Int32BitsToSingle(0x3F80_0000),
        ];
        byte[] encoded = new byte[Binary32Wire.Length];
        float[] decoded = new float[values.Length];

        // When: The shared TensorPack primitive encodes and decodes the payload
        TensorPackRecordPayload.EncodeBinary32(values, encoded);
        TensorPackRecordPayload.DecodeBinary32(Binary32Wire, decoded);

        // Then: The literal bytes and every reconstructed bit pattern are exact
        Assert.Equal(Binary32Wire, encoded);
        Assert.Equal(
            [0x0000_0000, unchecked((int)0x8000_0000U), 0x7FC1_2345, 0x3F80_0000],
            Array.ConvertAll(decoded, BitConverter.SingleToInt32Bits)
        );
    }

    /// <summary>Preserves literal bytes when a binary32 write begins inside one lane.</summary>
    /// <param name="byteOffset">The source byte offset selecting one unaligned lane position.</param>
    /// <param name="expectedHex">The literal thirteen-byte range at that offset.</param>
    [Theory]
    [InlineData(1, "000000000000804523c17f0000", Label = "one-byte-offset-head-bulk-tail")]
    [InlineData(2, "0000000000804523c17f000080", Label = "two-byte-offset-head-bulk-tail")]
    [InlineData(3, "00000000804523c17f0000803f", Label = "three-byte-offset-head-bulk")]
    public void ShouldMatchLiteralSliceWhenBinary32WriteStartsUnaligned(int byteOffset, string expectedHex)
    {
        // Given: Exact signed-zero and NaN words spanning every unaligned starting position
        float[] values =
        [
            BitConverter.UInt32BitsToSingle(0x0000_0000U),
            BitConverter.UInt32BitsToSingle(0x8000_0000U),
            BitConverter.UInt32BitsToSingle(0x7FC1_2345U),
            BitConverter.UInt32BitsToSingle(0x3F80_0000U),
        ];
        byte[] destination = new byte[13];

        // When: The range writer starts inside a binary32 lane
        TensorPackRecordPayload.WriteBinary32(values, checked((ulong)byteOffset), destination);

        // Then: Head, complete lanes, and tail match the independent literal wire slice
        Assert.Equal(Convert.FromHexString(expectedHex), destination);
    }

    /// <summary>Preserves untouched lane bytes while decoding one unaligned binary32 range.</summary>
    [Fact]
    public void ShouldPreserveOutsideBitsWhenBinary32RangeIsDecoded()
    {
        // Given: Four sentinel lanes and a literal range carrying signed zero and a NaN payload
        float sentinel = BitConverter.UInt32BitsToSingle(0x3F3F_3F3FU);
        float[] destination = [sentinel, sentinel, sentinel, sentinel];

        // When: Thirteen bytes are decoded beginning one byte inside the first lane
        TensorPackRecordPayload.DecodeBinary32(destination, byteOffset: 1, Binary32Wire.AsSpan(1, 13));

        // Then: The range is exact and the two outside sentinel fragments remain untouched
        Assert.Equal(
            [0x0000_003F, unchecked((int)0x8000_0000U), 0x7FC1_2345, unchecked((int)0x3F3F_0000U)],
            Array.ConvertAll(destination, BitConverter.SingleToInt32Bits)
        );
    }

    /// <summary>Copies one unsigned-byte range without interpreting its values.</summary>
    [Fact]
    public void ShouldCopyLiteralSliceWhenUnsigned8RangeIsTransferred()
    {
        // Given: One source range and a sentinel-backed semantic destination
        byte[] values = [0x10, 0x20, 0x30, 0x40, 0x50, 0x60];
        byte[] encoded = new byte[3];
        byte[] decoded = [0xA5, 0xA5, 0xA5, 0xA5, 0xA5];

        // When: The unsigned bytes are written from and copied into nonzero offsets
        TensorPackRecordPayload.WriteUnsigned8(values, byteOffset: 2, encoded);
        TensorPackRecordPayload.CopyUnsigned8(decoded, byteOffset: 1, encoded);

        // Then: Only the literal selected range is transferred
        Assert.Equal(Convert.FromHexString("304050"), encoded);
        Assert.Equal(Convert.FromHexString("a5304050a5"), decoded);
    }

    /// <summary>Preserves the frozen unsigned-64 little-endian byte order.</summary>
    [Fact]
    public void ShouldMatchLiteralWireWhenUnsigned64PayloadIsConverted()
    {
        // Given: One frozen scalar and its independently written wire image
        const ulong Value = 0x1122_3344_5566_7788UL;
        byte[] encoded = new byte[sizeof(ulong)];

        // When: The shared TensorPack primitive converts both directions
        TensorPackRecordPayload.EncodeUnsigned64(Value, encoded);
        ulong decoded = TensorPackRecordPayload.DecodeUnsigned64(Unsigned64Wire);

        // Then: Encoding and decoding match the literal known answer
        Assert.Equal(Unsigned64Wire, encoded);
        Assert.Equal(Value, decoded);
    }

    /// <summary>Preserves outside bytes when an unsigned-64 partial range is converted.</summary>
    [Fact]
    public void ShouldPreserveOutsideBytesWhenUnsigned64RangeIsConverted()
    {
        // Given: One frozen scalar and a different scalar supplying untouched outside bytes
        const ulong Source = 0x1122_3344_5566_7788UL;
        const ulong PriorDestination = 0xAABB_CCDD_EEFF_0011UL;
        byte[] encoded = new byte[5];

        // When: Five bytes are written and decoded beginning after the low byte
        TensorPackRecordPayload.WriteUnsigned64(Source, byteOffset: 1, encoded);
        ulong decoded = TensorPackRecordPayload.DecodeUnsigned64(PriorDestination, byteOffset: 1, encoded);

        // Then: Little-endian slice bytes and untouched high/low destination bytes are exact
        Assert.Equal(Convert.FromHexString("7766554433"), encoded);
        Assert.Equal(0xAABB_3344_5566_7711UL, decoded);
    }

    /// <summary>Rejects a caller-provided extent that cannot hold the exact scalar payload.</summary>
    [Fact]
    public void ShouldRejectMismatchedExtentWhenPayloadIsConverted()
    {
        // Given: One binary32 value and a destination one byte too short
        float[] values = [1.0F];
        byte[] destination = new byte[sizeof(float) - 1];

        // When: The shared TensorPack primitive is asked to encode it
        void Act()
        {
            TensorPackRecordPayload.EncodeBinary32(values, destination);
        }

        // Then: The structural mismatch is rejected before any partial conversion
        Assert.Throws<TensorPackConfigurationException>(Act);
    }
}
