using System;
using System.Numerics;
using Xunit;

namespace Kamerton.TensorPack.Tests;

/// <summary>Verifies BF16 serialization from literal bits, independently of engine numerics.</summary>
public sealed class BFloat16RecordPayloadTests
{
    private static readonly BFloat16[] Values =
    [
        BitConverter.UInt16BitsToBFloat16(0x0000),
        BitConverter.UInt16BitsToBFloat16(0x8000),
        BitConverter.UInt16BitsToBFloat16(0x7FC1),
        BitConverter.UInt16BitsToBFloat16(0x0001),
        BitConverter.UInt16BitsToBFloat16(0x3F80),
    ];

    /// <summary>Preserves signed zero, subnormal and NaN bits across aligned and partial reads.</summary>
    /// <param name="byteOffset">The byte offset into the independently specified payload.</param>
    /// <param name="expectedHex">The literal selected byte range.</param>
    [Theory]
    [InlineData(0UL, "00000080c17f0100803f", Label = "complete-payload")]
    [InlineData(1UL, "000080c17f010080", Label = "unaligned-head-and-tail")]
    [InlineData(3UL, "80", Label = "high-byte-only")]
    [InlineData(3UL, "80c17f01", Label = "head-complete-lane-and-tail")]
    [InlineData(2UL, "0080c17f01", Label = "aligned-head-partial-tail")]
    [InlineData(9UL, "3f", Label = "last-byte")]
    [InlineData(10UL, "", Label = "empty-at-end")]
    public void ShouldPreserveLiteralBitsWhenBFloat16RangeIsWritten(ulong byteOffset, string expectedHex)
    {
        // Given: Literal BF16 bit patterns and a sentinel-backed destination slice.
        byte[] expected = Convert.FromHexString(expectedHex);
        byte[] destination = new byte[expected.Length + 2];
        Array.Fill(destination, (byte)0xA5);

        // When: The shared writer copies the requested byte range without converting values.
        TensorPackRecordPayload.WriteBFloat16(Values, byteOffset, destination.AsSpan(1, expected.Length));

        // Then: The literal range is exact and both outside sentinel bytes remain untouched.
        Assert.Equal(expected, destination.AsSpan(1, expected.Length).ToArray());
        Assert.Equal(0xA5, destination[0]);
        Assert.Equal(0xA5, destination[^1]);
    }

    /// <summary>Rejects the complete request before writing if its extent is outside storage.</summary>
    /// <param name="byteOffset">The invalid source range start.</param>
    /// <param name="byteCount">The requested byte count.</param>
    [Theory]
    [InlineData(9UL, 2, Label = "partial-overrun")]
    [InlineData(10UL, 1, Label = "nonempty-at-end")]
    [InlineData(11UL, 0, Label = "empty-past-end")]
    [InlineData(ulong.MaxValue, 1, Label = "unsigned-offset-overflow")]
    public void ShouldLeaveDestinationUntouchedWhenBFloat16RangeExceedsStorage(ulong byteOffset, int byteCount)
    {
        // Given: An invalid byte range and a destination containing sentinel bytes.
        byte[] destination = new byte[byteCount];
        Array.Fill(destination, (byte)0xA5);
        byte[] before = (byte[])destination.Clone();

        // When: The shared writer validates the whole range before copying its first byte.
        void Act()
        {
            TensorPackRecordPayload.WriteBFloat16(Values, byteOffset, destination);
        }

        // Then: The extent refusal does not partially overwrite the destination.
        Assert.Throws<TensorPackConfigurationException>(Act);
        Assert.Equal(before, destination);
    }
}
