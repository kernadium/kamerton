using System;
using System.Buffers.Binary;

namespace Kamerton.TensorPack;

internal static class Crc32IsoHdlc
{
    // contract: TENSORPACK-001 fixes this CRC-32/ISO-HDLC polynomial;
    // changing it changes every nonempty TensorPack payload checksum.
    private const uint ReflectedPolynomial = 0xEDB8_8320;
    private const int SlicingWidth = 8;
    private const int ByteValues = 256;
    private static readonly ReadOnlyMemory<uint> Tables = CreateTables();

    internal const uint InitialRemainder = uint.MaxValue;

    internal static uint Compute(ReadOnlySpan<byte> bytes)
    {
        return Complete(Update(InitialRemainder, bytes));
    }

    internal static uint Complete(uint remainder)
    {
        return ~remainder;
    }

    internal static uint Update(uint remainder, ReadOnlySpan<byte> bytes)
    {
        ReadOnlySpan<uint> tables = Tables.Span;
        while (bytes.Length >= SlicingWidth)
        {
            uint low = BinaryPrimitives.ReadUInt32LittleEndian(bytes) ^ remainder;
            uint high = BinaryPrimitives.ReadUInt32LittleEndian(bytes[sizeof(uint)..]);
            remainder =
                tables[(7 * ByteValues) + (int)(low & 0xFF)]
                ^ tables[(6 * ByteValues) + (int)((low >> 8) & 0xFF)]
                ^ tables[(5 * ByteValues) + (int)((low >> 16) & 0xFF)]
                ^ tables[(4 * ByteValues) + (int)(low >> 24)]
                ^ tables[(3 * ByteValues) + (int)(high & 0xFF)]
                ^ tables[(2 * ByteValues) + (int)((high >> 8) & 0xFF)]
                ^ tables[ByteValues + (int)((high >> 16) & 0xFF)]
                ^ tables[(int)(high >> 24)];
            bytes = bytes[SlicingWidth..];
        }
        foreach (byte value in bytes)
        {
            remainder = (remainder >> 8) ^ tables[(int)((remainder ^ value) & 0xFF)];
        }

        return remainder;
    }

    private static ReadOnlyMemory<uint> CreateTables()
    {
        // Row0 applies the contract's eight reflected polynomial steps.
        // RowN appends N zero bytes, giving slicing-by8 with identical wire bits.
        // Private read-only memory never escapes or changes after initialization.
        uint[] tables = new uint[SlicingWidth * ByteValues];
        for (int entry = 0; entry < ByteValues; entry++)
        {
            uint remainder = (uint)entry;
            for (int bit = 0; bit < 8; bit++)
            {
                uint lowBitMask = unchecked(0U - (remainder & 1U));
                remainder = (remainder >> 1) ^ (ReflectedPolynomial & lowBitMask);
            }
            tables[entry] = remainder;
        }
        for (int entry = 0; entry < ByteValues; entry++)
        {
            uint remainder = tables[entry];
            for (int slice = 1; slice < SlicingWidth; slice++)
            {
                remainder = (remainder >> 8) ^ tables[(int)(remainder & 0xFF)];
                tables[(slice * ByteValues) + entry] = remainder;
            }
        }

        return tables;
    }
}
