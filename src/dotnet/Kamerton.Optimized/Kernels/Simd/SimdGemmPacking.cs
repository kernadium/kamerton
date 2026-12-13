using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Contiguous FP32 micro-panel packers widening BFloat16/float source tiles once per block.</summary>
internal static class SimdGemmPacking
{
    /// <summary>
    /// Packs batch-major source[kStart..kStart+kLen, colStart..colStart+colLen] into panelWidth-wide
    /// contiguous FP32 micro-panels ordered [panel, depth, lane] with zero padding on partial tails.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void PackBatchMajorPanels<TStorage>(
        ReadOnlySpan<TStorage> source,
        int sourceStride,
        int kStart,
        int kLen,
        int colStart,
        int colLen,
        int panelWidth,
        Span<float> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdGemmScalarPacking.RequireSourceBounds(source.Length, sourceStride, kStart, kLen, colStart, colLen);
        SimdGemmScalarPacking.RequirePackedExtent(destination.Length, colLen, kLen, panelWidth, nameof(destination));
        if (Vector512.IsHardwareAccelerated)
        {
            if (panelWidth == SimdGemmTileSizes.WideMr)
            {
                PackWide8(source, sourceStride, kStart, kLen, colStart, colLen, destination);
                return;
            }

            if (panelWidth == SimdGemmTileSizes.WideNr)
            {
                PackWide32(source, sourceStride, kStart, kLen, colStart, colLen, destination);
                return;
            }
        }

        SimdGemmScalarPacking.PackScalar(source, sourceStride, kStart, kLen, colStart, colLen, panelWidth, destination);
    }

    /// <summary>Accumulates bias gradients strictly ascending in depth directly from packed FP32 A panels.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void AccumulateBiasFromPackedA(
        ReadOnlySpan<float> aPack,
        int mLen,
        int kLen,
        int mr,
        Span<float> biasSlice,
        bool overwrite
    )
    {
        SimdGemmScalarPacking.RequirePackedExtent(aPack.Length, mLen, kLen, mr, nameof(aPack));
        if (biasSlice.Length < mLen)
        {
            throw new ArgumentException("Bias gradient destination slice is too small.", nameof(biasSlice));
        }

        int panelStride = checked(kLen * mr);
        int fullPanels = mLen / mr;
        ref float aRef = ref MemoryMarshal.GetReference(aPack);
        ref float biasRef = ref MemoryMarshal.GetReference(biasSlice);
        if (mr == SimdGemmTileSizes.WideMr && Vector256.IsHardwareAccelerated)
        {
            for (int panel = 0; panel < fullPanels; panel++)
            {
                nuint biasOffset = (nuint)(panel * 8);
                Vector256<float> acc = overwrite
                    ? Vector256<float>.Zero
                    : Vector256.LoadUnsafe(ref biasRef, biasOffset);
                nuint baseOffset = (nuint)(panel * panelStride);
                for (int depth = 0; depth < kLen; depth++)
                {
                    acc += Vector256.LoadUnsafe(ref aRef, baseOffset + (nuint)(depth * 8));
                }

                acc.StoreUnsafe(ref biasRef, biasOffset);
            }

            SimdGemmScalarPacking.AccumulateBiasTail(aPack, fullPanels * mr, mLen, kLen, mr, biasSlice, overwrite);
            return;
        }

        SimdGemmScalarPacking.AccumulateBiasTail(aPack, 0, mLen, kLen, mr, biasSlice, overwrite);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackWide8<TStorage>(
        ReadOnlySpan<TStorage> source,
        int sourceStride,
        int kStart,
        int kLen,
        int colStart,
        int colLen,
        Span<float> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int panelStride = kLen * 8;
        int full16 = colLen / 16;
        int tailStart = full16 * 16;
        bool hasEightTail = (colLen - tailStart) >= 8;
        int scalarStart = hasEightTail ? tailStart + 8 : tailStart;
        int scalarRem = colLen - scalarStart;
        ref float dstRef = ref MemoryMarshal.GetReference(destination);
        for (int depth = 0; depth < kLen; depth++)
        {
            int rowBase = ((kStart + depth) * sourceStride) + colStart;
            int depthOffset = depth * 8;
            for (int pair = 0; pair < full16; pair++)
            {
                Vector512<float> wide = LoadWide16(source, rowBase + (pair * 16));
                int panel = pair * 2;
                wide.GetLower().StoreUnsafe(ref dstRef, (nuint)((panel * panelStride) + depthOffset));
                wide.GetUpper().StoreUnsafe(ref dstRef, (nuint)(((panel + 1) * panelStride) + depthOffset));
            }

            if (hasEightTail)
            {
                int panel = full16 * 2;
                LoadWide8(source, rowBase + tailStart)
                    .StoreUnsafe(ref dstRef, (nuint)((panel * panelStride) + depthOffset));
            }

            if (scalarRem > 0)
            {
                int panel = scalarStart / 8;
                nint dstBase = (panel * panelStride) + depthOffset;
                for (int lane = 0; lane < scalarRem; lane++)
                {
                    Unsafe.Add(ref dstRef, dstBase + lane) = SimdFloatingStorage<TStorage>.Load(
                        source[rowBase + scalarStart + lane]
                    );
                }

                for (int lane = scalarRem; lane < 8; lane++)
                {
                    Unsafe.Add(ref dstRef, dstBase + lane) = 0.0F;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackWide32<TStorage>(
        ReadOnlySpan<TStorage> source,
        int sourceStride,
        int kStart,
        int kLen,
        int colStart,
        int colLen,
        Span<float> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int panelStride = kLen * 32;
        int fullPanels = colLen / 32;
        int remStart = fullPanels * 32;
        int remCols = colLen - remStart;
        ref float dstRef = ref MemoryMarshal.GetReference(destination);
        for (int depth = 0; depth < kLen; depth++)
        {
            int rowBase = ((kStart + depth) * sourceStride) + colStart;
            int depthOffset = depth * 32;
            for (int panel = 0; panel < fullPanels; panel++)
            {
                int srcCol = rowBase + (panel * 32);
                nuint dstOffset = (nuint)((panel * panelStride) + depthOffset);
                LoadWide16(source, srcCol).StoreUnsafe(ref dstRef, dstOffset);
                LoadWide16(source, srcCol + 16).StoreUnsafe(ref dstRef, dstOffset + 16);
            }

            if (remCols > 0)
            {
                PackWide32Tail(
                    source,
                    rowBase + remStart,
                    remCols,
                    ref dstRef,
                    (fullPanels * panelStride) + depthOffset
                );
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackWide32Tail<TStorage>(
        ReadOnlySpan<TStorage> source,
        int srcBase,
        int remCols,
        ref float dstRef,
        int dstBase
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int col = 0;
        if (remCols >= 16)
        {
            LoadWide16(source, srcBase).StoreUnsafe(ref dstRef, (nuint)dstBase);
            col = 16;
        }

        for (; col < remCols; col++)
        {
            Unsafe.Add(ref dstRef, dstBase + col) = SimdFloatingStorage<TStorage>.Load(source[srcBase + col]);
        }

        for (; col < 32; col++)
        {
            Unsafe.Add(ref dstRef, dstBase + col) = 0.0F;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<float> LoadWide16<TStorage>(ReadOnlySpan<TStorage> source, int offset)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        if (typeof(TStorage) == typeof(float))
        {
            ref float floatRef = ref MemoryMarshal.GetReference(MemoryMarshal.Cast<TStorage, float>(source));
            return Vector512.LoadUnsafe(ref floatRef, (nuint)offset);
        }

        _ = FloatTensor<TStorage>.DataType;
        ref ushort bitsRef = ref MemoryMarshal.GetReference(MemoryMarshal.Cast<TStorage, ushort>(source));
        Vector256<ushort> raw = Vector256.LoadUnsafe(ref bitsRef, (nuint)offset);
        return (Vector512.WidenLower(Vector512.Create(raw, Vector256<ushort>.Zero)) << 16).AsSingle();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> LoadWide8<TStorage>(ReadOnlySpan<TStorage> source, int offset)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        if (typeof(TStorage) == typeof(float))
        {
            ref float floatRef = ref MemoryMarshal.GetReference(MemoryMarshal.Cast<TStorage, float>(source));
            return Vector256.LoadUnsafe(ref floatRef, (nuint)offset);
        }

        _ = FloatTensor<TStorage>.DataType;
        ref ushort bitsRef = ref MemoryMarshal.GetReference(MemoryMarshal.Cast<TStorage, ushort>(source));
        Vector128<ushort> raw = Vector128.LoadUnsafe(ref bitsRef, (nuint)offset);
        return (Vector256.WidenLower(Vector256.Create(raw, Vector128<ushort>.Zero)) << 16).AsSingle();
    }
}

/// <summary>Checked scalar micro-panel packer, bias tail accumulation, and pack bounds guards.</summary>
internal static class SimdGemmScalarPacking
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void PackScalar<TStorage>(
        ReadOnlySpan<TStorage> source,
        int sourceStride,
        int kStart,
        int kLen,
        int colStart,
        int colLen,
        int panelWidth,
        Span<float> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireSourceBounds(source.Length, sourceStride, kStart, kLen, colStart, colLen);
        RequirePackedExtent(destination.Length, colLen, kLen, panelWidth, nameof(destination));
        int panelStride = checked(kLen * panelWidth);
        int panelCount = checked(colLen + panelWidth - 1) / panelWidth;
        ref float dstRef = ref MemoryMarshal.GetReference(destination);
        for (int panel = 0; panel < panelCount; panel++)
        {
            int panelStart = panel * panelWidth;
            int lanes = Math.Min(panelWidth, colLen - panelStart);
            int panelBase = panel * panelStride;
            for (int depth = 0; depth < kLen; depth++)
            {
                int srcBase = ((kStart + depth) * sourceStride) + colStart + panelStart;
                nint dstBase = panelBase + (depth * panelWidth);
                for (int lane = 0; lane < lanes; lane++)
                {
                    Unsafe.Add(ref dstRef, dstBase + lane) = SimdFloatingStorage<TStorage>.Load(source[srcBase + lane]);
                }

                for (int lane = lanes; lane < panelWidth; lane++)
                {
                    Unsafe.Add(ref dstRef, dstBase + lane) = 0.0F;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void AccumulateBiasTail(
        ReadOnlySpan<float> aPack,
        int startRow,
        int mLen,
        int kLen,
        int mr,
        Span<float> biasSlice,
        bool overwrite
    )
    {
        RequirePackedExtent(aPack.Length, mLen, kLen, mr, nameof(aPack));
        if (startRow < 0 || startRow > mLen)
        {
            throw new ArgumentException("Bias tail start row is out of range.", nameof(startRow));
        }

        if (biasSlice.Length < mLen)
        {
            throw new ArgumentException("Bias gradient destination slice is too small.", nameof(biasSlice));
        }

        int panelStride = checked(kLen * mr);
        ref float aRef = ref MemoryMarshal.GetReference(aPack);
        for (int row = startRow; row < mLen; row++)
        {
            int panel = row / mr;
            int localRow = row % mr;
            float sum = overwrite ? 0.0F : biasSlice[row];
            nint panelBase = (panel * panelStride) + localRow;
            for (int depth = 0; depth < kLen; depth++)
            {
                sum += Unsafe.Add(ref aRef, panelBase + (depth * mr));
            }

            biasSlice[row] = sum;
        }
    }

    internal static void RequireSourceBounds(
        int sourceLength,
        int sourceStride,
        int kStart,
        int kLen,
        int colStart,
        int colLen
    )
    {
        if (
            kStart < 0
            || kLen <= 0
            || colStart < 0
            || colLen <= 0
            || sourceStride < checked(colStart + colLen)
            || checked((long)(kStart + kLen) * sourceStride) > sourceLength
        )
        {
            throw new ArgumentException("GEMM pack source range exceeds input buffer bounds.");
        }
    }

    internal static void RequirePackedExtent(int bufferLength, int extent, int kLen, int panelWidth, string paramName)
    {
        if (extent <= 0 || kLen <= 0 || panelWidth <= 0)
        {
            throw new ArgumentException("Packed GEMM panel dimensions must be positive.", paramName);
        }

        long panelCount = checked((long)extent + panelWidth - 1) / panelWidth;
        long requiredLength = checked(panelCount * kLen * panelWidth);
        if (bufferLength < requiredLength)
        {
            throw new ArgumentException("Packed GEMM panel buffer is too small.", paramName);
        }
    }
}
