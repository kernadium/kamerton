using System;
using System.Buffers.Binary;
using System.Numerics;

namespace Kamerton.TensorPack;

/// <summary>Converts TensorPack scalar payloads without interpreting optimizer semantics.</summary>
internal static class TensorPackRecordPayload
{
    internal static void EncodeBinary32(ReadOnlySpan<float> values, Span<byte> destination)
    {
        RequireByteCount(destination.Length, checked(values.Length * sizeof(float)));
        for (int valueIndex = 0; valueIndex < values.Length; valueIndex++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(
                destination.Slice(valueIndex * sizeof(float), sizeof(float)),
                BitConverter.SingleToInt32Bits(values[valueIndex])
            );
        }
    }

    internal static void EncodeUnsigned64(ulong value, Span<byte> destination)
    {
        RequireByteCount(destination.Length, sizeof(ulong));
        BinaryPrimitives.WriteUInt64LittleEndian(destination, value);
    }

    internal static void WriteBinary32(ReadOnlySpan<float> values, ulong byteOffset, Span<byte> destination)
    {
        if (destination.IsEmpty)
        {
            return;
        }

        int valueIndex = checked((int)(byteOffset / sizeof(float)));
        int laneByteIndex = checked((int)(byteOffset % sizeof(float)));
        if (laneByteIndex != 0)
        {
            int headByteCount = Math.Min(sizeof(float) - laneByteIndex, destination.Length);
            WritePartialBinary32Lane(
                BitConverter.SingleToUInt32Bits(values[valueIndex]),
                laneByteIndex,
                destination[..headByteCount]
            );
            destination = destination[headByteCount..];
            if (destination.IsEmpty)
            {
                return;
            }

            valueIndex++;
        }

        int completeLaneCount = destination.Length / sizeof(float);
        if (completeLaneCount != 0)
        {
            int completeByteCount = checked(completeLaneCount * sizeof(float));
            WriteCompleteBinary32Lanes(values.Slice(valueIndex, completeLaneCount), destination[..completeByteCount]);
            valueIndex = checked(valueIndex + completeLaneCount);
            destination = destination[completeByteCount..];
        }

        if (!destination.IsEmpty)
        {
            WritePartialBinary32Lane(
                BitConverter.SingleToUInt32Bits(values[valueIndex]),
                laneByteIndex: 0,
                destination
            );
        }
    }

    internal static void WriteUnsigned8(ReadOnlySpan<byte> values, ulong byteOffset, Span<byte> destination)
    {
        values.Slice(checked((int)byteOffset), destination.Length).CopyTo(destination);
    }

    internal static void WriteBFloat16(ReadOnlySpan<BFloat16> values, ulong byteOffset, Span<byte> destination)
    {
        ulong extent = checked((ulong)values.Length * sizeof(ushort));
        if (byteOffset > extent || (ulong)destination.Length > extent - byteOffset)
        {
            throw new TensorPackConfigurationException("BFloat16 payload range exceeds its storage.");
        }

        if (destination.IsEmpty)
        {
            return;
        }

        int index = checked((int)(byteOffset / sizeof(ushort)));
        if (byteOffset % sizeof(ushort) != 0)
        {
            destination[0] = (byte)(BitConverter.BFloat16ToUInt16Bits(values[index++]) >> 8);
            destination = destination[1..];
        }

        while (destination.Length >= sizeof(ushort))
        {
            BinaryPrimitives.WriteUInt16LittleEndian(destination, BitConverter.BFloat16ToUInt16Bits(values[index++]));
            destination = destination[sizeof(ushort)..];
        }

        if (!destination.IsEmpty)
        {
            destination[0] = (byte)(BitConverter.BFloat16ToUInt16Bits(values[index]) & byte.MaxValue);
        }
    }

    internal static void WriteUnsigned64(ulong value, ulong byteOffset, Span<byte> destination)
    {
        for (int destinationIndex = 0; destinationIndex < destination.Length; destinationIndex++)
        {
            int byteIndex = checked((int)(byteOffset + checked((ulong)destinationIndex)));
            destination[destinationIndex] = (byte)((value >> (byteIndex * 8)) & 0xffUL);
        }
    }

    internal static void DecodeBinary32(ReadOnlySpan<byte> payload, Span<float> destination)
    {
        RequireByteCount(payload.Length, checked(destination.Length * sizeof(float)));
        for (int valueIndex = 0; valueIndex < destination.Length; valueIndex++)
        {
            int bits = BinaryPrimitives.ReadInt32LittleEndian(payload.Slice(valueIndex * sizeof(float), sizeof(float)));
            destination[valueIndex] = BitConverter.Int32BitsToSingle(bits);
        }
    }

    internal static void DecodeBinary32(Span<float> destination, ulong byteOffset, ReadOnlySpan<byte> source)
    {
        if (source.IsEmpty)
        {
            return;
        }

        int valueIndex = checked((int)(byteOffset / sizeof(float)));
        int laneByteIndex = checked((int)(byteOffset % sizeof(float)));
        if (laneByteIndex != 0)
        {
            int headByteCount = Math.Min(sizeof(float) - laneByteIndex, source.Length);
            destination[valueIndex] = DecodePartialBinary32Lane(
                destination[valueIndex],
                laneByteIndex,
                source[..headByteCount]
            );
            source = source[headByteCount..];
            valueIndex++;
        }

        while (source.Length >= sizeof(float))
        {
            destination[valueIndex++] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadInt32LittleEndian(source));
            source = source[sizeof(float)..];
        }

        if (!source.IsEmpty)
        {
            destination[valueIndex] = DecodePartialBinary32Lane(destination[valueIndex], laneByteIndex: 0, source);
        }
    }

    private static float DecodePartialBinary32Lane(float priorValue, int laneByteIndex, ReadOnlySpan<byte> source)
    {
        uint bits = BitConverter.SingleToUInt32Bits(priorValue);
        for (int index = 0; index < source.Length; index++)
        {
            int bitOffset = checked((laneByteIndex + index) * 8);
            uint mask = 0xffU << bitOffset;
            bits = (bits & ~mask) | ((uint)source[index] << bitOffset);
        }

        return BitConverter.UInt32BitsToSingle(bits);
    }

    internal static void CopyUnsigned8(Span<byte> destination, ulong byteOffset, ReadOnlySpan<byte> source)
    {
        source.CopyTo(destination[checked((int)byteOffset)..]);
    }

    internal static ulong DecodeUnsigned64(ReadOnlySpan<byte> payload)
    {
        RequireByteCount(payload.Length, sizeof(ulong));
        return BinaryPrimitives.ReadUInt64LittleEndian(payload);
    }

    internal static ulong DecodeUnsigned64(ulong currentValue, ulong byteOffset, ReadOnlySpan<byte> source)
    {
        for (int sourceIndex = 0; sourceIndex < source.Length; sourceIndex++)
        {
            int byteIndex = checked((int)(byteOffset + checked((ulong)sourceIndex)));
            ulong mask = 0xffUL << (byteIndex * 8);
            currentValue = (currentValue & ~mask) | ((ulong)source[sourceIndex] << (byteIndex * 8));
        }

        return currentValue;
    }

    private static void WriteCompleteBinary32Lanes(ReadOnlySpan<float> values, Span<byte> destination)
    {
        // Hot path: bulk TensorPack reads encode one UInt32 lane at a time without workspace;
        // only the request-boundary head and tail retain byte-wise handling.
        for (int valueIndex = 0; valueIndex < values.Length; valueIndex++)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(destination, BitConverter.SingleToUInt32Bits(values[valueIndex]));
            destination = destination[sizeof(float)..];
        }
    }

    private static void WritePartialBinary32Lane(uint laneBits, int laneByteIndex, Span<byte> destination)
    {
        for (int destinationIndex = 0; destinationIndex < destination.Length; destinationIndex++)
        {
            int bitOffset = checked((laneByteIndex + destinationIndex) * 8);
            destination[destinationIndex] = (byte)((laneBits >> bitOffset) & byte.MaxValue);
        }
    }

    private static void RequireByteCount(int actual, int expected)
    {
        if (actual != expected)
        {
            throw new TensorPackConfigurationException("TensorPack scalar payload and destination extents disagree.");
        }
    }
}
