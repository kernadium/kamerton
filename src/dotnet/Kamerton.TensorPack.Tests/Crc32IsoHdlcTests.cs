using System;
using Xunit;
using Xunit.v3;

[assembly: Parallelization(MaxThreads = 8)]

namespace Kamerton.TensorPack.Tests;

/// <summary>Verifies slicing-by8 against the independent bitwise ISO-HDLC oracle.</summary>
public sealed class Crc32IsoHdlcTests
{
    /// <summary>Every tail around8 and every input alignment preserves exact CRC bits.</summary>
    /// <param name="length">The bounded payload extent.</param>
    [Theory]
    [InlineData(0, Label = "empty")]
    [InlineData(1, Label = "one-byte")]
    [InlineData(7, Label = "before-eight")]
    [InlineData(8, Label = "eight")]
    [InlineData(9, Label = "after-eight")]
    [InlineData(15, Label = "before-sixteen")]
    [InlineData(16, Label = "sixteen")]
    [InlineData(17, Label = "after-sixteen")]
    [InlineData(31, Label = "before-thirty-two")]
    [InlineData(32, Label = "thirty-two")]
    [InlineData(33, Label = "after-thirty-two")]
    [InlineData(255, Label = "before-table-width")]
    [InlineData(256, Label = "table-width")]
    [InlineData(257, Label = "after-table-width")]
    public void ShouldPreserveCrcBitsWhenTailLengthAndInputAlignmentVary(int length)
    {
        // Given: Deterministic random byte data, not numerical or performance evidence.
        byte[] storage = RandomBytes(length + 8);
        for (int alignment = 0; alignment < 8; alignment++)
        {
            ReadOnlySpan<byte> bytes = storage.AsSpan(alignment, length);
            // When: Both the public calculation and incremental leaf process this span.
            uint actual = Crc32IsoHdlc.Compute(bytes);
            // Then: Initialization and final complement preserve every old wire bit.
            Assert.Equal(~BitwiseUpdate(uint.MaxValue, bytes), actual);
        }
    }

    /// <summary>A bounded large payload exercises repeated full slices and all final tail lengths.</summary>
    [Fact]
    public void ShouldPreserveLargeRandomCrcWhenFullSlicesPrecedeEachTail()
    {
        // Given: One 4 MiB random buffer with an unaligned view and room for all tails.
        const int PayloadBytes = 4 * 1024 * 1024;
        byte[] storage = RandomBytes(PayloadBytes + 16);

        // When: Every tail length of the view is computed.
        uint[] actual = new uint[8];
        for (int tail = 0; tail < actual.Length; tail++)
        {
            actual[tail] = Crc32IsoHdlc.Compute(storage.AsSpan(3, PayloadBytes + tail));
        }

        // Then: The bitwise algorithm is the oracle, not another table implementation.
        for (int tail = 0; tail < actual.Length; tail++)
        {
            Assert.Equal(~BitwiseUpdate(uint.MaxValue, storage.AsSpan(3, PayloadBytes + tail)), actual[tail]);
        }
    }

    /// <summary>Incremental updates accept arbitrary prior remainders and unaligned chunk boundaries.</summary>
    [Fact]
    public void ShouldPreserveStreamingRemainderWhenChunksSplitTheEightByteSlices()
    {
        // Given: Bounded data and varied prior states; no complete-only reinitialization is allowed.
        byte[] storage = RandomBytes(65539);
        ReadOnlySpan<byte> bytes = storage.AsSpan(3);
        foreach (uint initial in new uint[] { 0, 1, 0x1234_5678, uint.MaxValue })
        {
            uint expected = BitwiseUpdate(initial, bytes);
            foreach (int chunkSize in new[] { 1, 7, 8, 9, 63, 64, 65, 4093, 65536 })
            {
                uint remainder = initial;
                for (int offset = 0; offset < bytes.Length; offset += chunkSize)
                {
                    // When: Exact successive pieces and empty pieces use the existing Update contract.
                    remainder = Crc32IsoHdlc.Update(
                        remainder,
                        bytes.Slice(offset, Math.Min(chunkSize, bytes.Length - offset))
                    );
                    remainder = Crc32IsoHdlc.Update(remainder, []);
                }
                // Then: Neither alignment, empty chunks nor final complement changes the stream.
                Assert.Equal(expected, remainder);
                Assert.Equal(~expected, Crc32IsoHdlc.Complete(remainder));
            }
        }
    }

    private static byte[] RandomBytes(int length)
    {
        byte[] bytes = new byte[length];
        new Random(0x123).NextBytes(bytes);
        return bytes;
    }

    private static uint BitwiseUpdate(uint remainder, ReadOnlySpan<byte> bytes)
    {
        // Prior production implementation retained only as a slow test oracle.
        foreach (byte value in bytes)
        {
            remainder ^= value;
            for (int bit = 0; bit < 8; bit++)
            {
                uint lowBitMask = unchecked(0U - (remainder & 1U));
                remainder = (remainder >> 1) ^ (0xEDB8_8320U & lowBitMask);
            }
        }
        return remainder;
    }
}
