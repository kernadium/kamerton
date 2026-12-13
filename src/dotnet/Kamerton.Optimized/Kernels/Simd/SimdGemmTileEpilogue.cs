using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Checked FP32 tile epilogue applying optional bias and exact TStorage rounding/narrowing.</summary>
internal static class SimdGemmTileEpilogue
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void StoreTile<TStorage>(
        ReadOnlySpan<float> cScratch,
        int rowLen,
        int colLen,
        ReadOnlySpan<TStorage> bias,
        int colOffset,
        Span<TStorage> destination,
        int rowOffset,
        int destStride,
        bool useWide
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireStoreTileBounds(
            cScratch.Length,
            rowLen,
            colLen,
            bias.Length,
            colOffset,
            destination.Length,
            rowOffset,
            destStride
        );
        bool includeBias = !bias.IsEmpty;
        if (typeof(TStorage) == typeof(float))
        {
            StoreTileFloat(
                cScratch,
                rowLen,
                colLen,
                MemoryMarshal.Cast<TStorage, float>(bias),
                includeBias,
                colOffset,
                MemoryMarshal.Cast<TStorage, float>(destination),
                rowOffset,
                destStride,
                useWide
            );
            return;
        }

        _ = FloatTensor<TStorage>.DataType;
        StoreTileBFloat16(
            cScratch,
            rowLen,
            colLen,
            bias,
            includeBias,
            colOffset,
            destination,
            rowOffset,
            destStride,
            useWide
        );
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void StoreTileFloat(
        ReadOnlySpan<float> cScratch,
        int rowLen,
        int colLen,
        ReadOnlySpan<float> bias,
        bool includeBias,
        int colOffset,
        Span<float> destination,
        int rowOffset,
        int destStride,
        bool useWide
    )
    {
        for (int row = 0; row < rowLen; row++)
        {
            ReadOnlySpan<float> srcRow = cScratch.Slice(row * colLen, colLen);
            Span<float> dstRow = destination.Slice(((rowOffset + row) * destStride) + colOffset, colLen);
            if (!includeBias)
            {
                srcRow.CopyTo(dstRow);
                continue;
            }

            StoreFloatRowWithBias(srcRow, bias.Slice(colOffset, colLen), dstRow, useWide);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreFloatRowWithBias(
        ReadOnlySpan<float> srcRow,
        ReadOnlySpan<float> biasSlice,
        Span<float> dstRow,
        bool useWide
    )
    {
        int col = 0;
        int colLen = srcRow.Length;
        if (useWide)
        {
            ref float srcRef = ref MemoryMarshal.GetReference(srcRow);
            ref float biasRef = ref MemoryMarshal.GetReference(biasSlice);
            ref float dstRef = ref MemoryMarshal.GetReference(dstRow);
            for (; col + 16 <= colLen; col += 16)
            {
                nuint offset = (nuint)col;
                (Vector512.LoadUnsafe(ref srcRef, offset) + Vector512.LoadUnsafe(ref biasRef, offset)).StoreUnsafe(
                    ref dstRef,
                    offset
                );
            }
        }
        else
        {
            int width = Vector<float>.Count;
            for (; col + width <= colLen; col += width)
            {
                (new Vector<float>(srcRow[col..]) + new Vector<float>(biasSlice[col..])).CopyTo(dstRow[col..]);
            }
        }

        for (; col < colLen; col++)
        {
            dstRow[col] = srcRow[col] + biasSlice[col];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void StoreTileBFloat16<TStorage>(
        ReadOnlySpan<float> cScratch,
        int rowLen,
        int colLen,
        ReadOnlySpan<TStorage> bias,
        bool includeBias,
        int colOffset,
        Span<TStorage> destination,
        int rowOffset,
        int destStride,
        bool useWide
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int portableWidth = Vector<float>.Count;
        for (int row = 0; row < rowLen; row++)
        {
            ReadOnlySpan<float> srcRow = cScratch.Slice(row * colLen, colLen);
            Span<TStorage> dstRow = destination.Slice(((rowOffset + row) * destStride) + colOffset, colLen);
            Span<ushort> dstWords = MemoryMarshal.Cast<TStorage, ushort>(dstRow);
            int col = useWide
                ? StoreBFloat16Wide(srcRow, bias, includeBias, colOffset, dstWords)
                : StoreBFloat16Portable(srcRow, bias, includeBias, colOffset, dstWords, portableWidth);
            for (; col < colLen; col++)
            {
                float value = srcRow[col];
                if (includeBias)
                {
                    value += SimdFloatingStorage<TStorage>.Load(bias[colOffset + col]);
                }

                SimdFloatingStorage<TStorage>.Store(value, dstRow, col);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int StoreBFloat16Wide<TStorage>(
        ReadOnlySpan<float> srcRow,
        ReadOnlySpan<TStorage> bias,
        bool includeBias,
        int colOffset,
        Span<ushort> dstWords
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int col = 0;
        int colLen = srcRow.Length;
        ref float srcRef = ref MemoryMarshal.GetReference(srcRow);
        for (; col + 16 <= colLen; col += 16)
        {
            Vector512<float> value = Vector512.LoadUnsafe(ref srcRef, (nuint)col);
            if (includeBias)
            {
                value += SimdGemmPacking.LoadWide16(bias, colOffset + col);
            }

            SimdBFloat16Store.StoreWide(value, dstWords.Slice(col, 16));
        }

        return col;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int StoreBFloat16Portable<TStorage>(
        ReadOnlySpan<float> srcRow,
        ReadOnlySpan<TStorage> bias,
        bool includeBias,
        int colOffset,
        Span<ushort> dstWords,
        int width
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int col = 0;
        int colLen = srcRow.Length;
        ReadOnlySpan<ushort> biasWords = includeBias ? MemoryMarshal.Cast<TStorage, ushort>(bias) : default;
        for (; col + width <= colLen; col += width)
        {
            Vector<float> value = new(srcRow[col..]);
            if (includeBias)
            {
                value += LoadPortableBFloat16(biasWords, colOffset + col, width);
            }

            SimdBFloat16Store.StorePortable(value, dstWords.Slice(col, width));
        }

        return col;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<float> LoadPortableBFloat16(ReadOnlySpan<ushort> words, int offset, int width)
    {
        ReadOnlySpan<ushort> slice = words[offset..];
        Vector<ushort> packed =
            slice.Length >= Vector<ushort>.Count ? new Vector<ushort>(slice) : PackPortableBiasTail(slice, width);
        return Vector.AsVectorSingle(Vector.WidenLower(packed) << 16);
    }

    private static Vector<ushort> PackPortableBiasTail(ReadOnlySpan<ushort> slice, int width)
    {
        Span<ushort> tail = stackalloc ushort[Vector<ushort>.Count];
        tail.Clear();
        slice[..width].CopyTo(tail);
        return new Vector<ushort>(tail);
    }

    private static void RequireStoreTileBounds(
        int scratchLength,
        int rowLen,
        int colLen,
        int biasLength,
        int colOffset,
        int destinationLength,
        int rowOffset,
        int destStride
    )
    {
        if (rowLen <= 0 || colLen <= 0 || scratchLength < checked((long)rowLen * colLen))
        {
            throw new ArgumentException("GEMM epilogue scratch extents are invalid.");
        }

        if (
            rowOffset < 0
            || colOffset < 0
            || destStride < checked(colOffset + colLen)
            || checked(((long)(rowOffset + rowLen - 1) * destStride) + colOffset + colLen) > destinationLength
        )
        {
            throw new ArgumentException("GEMM epilogue destination extents exceed buffer bounds.");
        }

        if (biasLength > 0 && biasLength < checked(colOffset + colLen))
        {
            throw new ArgumentException("GEMM epilogue bias slice is too small.");
        }
    }
}
