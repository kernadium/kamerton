using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>
/// Checked transposed micro-panel packer turning row-major [extent, K] tiles into contiguous
/// [panel, depth, lane] FP32 panels for forward projections and input-gradient GEMM.
/// </summary>
internal static class SimdGemmTransposedPacking
{
    private static readonly Vector512<int> InterleavePairs = Vector512.Create(
        0,
        8,
        1,
        9,
        2,
        10,
        3,
        11,
        4,
        12,
        5,
        13,
        6,
        14,
        7,
        15
    );

    private static readonly Vector512<int> InterleaveQuads = Vector512.Create(
        0,
        1,
        8,
        9,
        2,
        3,
        10,
        11,
        4,
        5,
        12,
        13,
        6,
        7,
        14,
        15
    );

    private static readonly Vector512<int> InterleaveOctets = Vector512.Create(
        0,
        1,
        2,
        3,
        8,
        9,
        10,
        11,
        4,
        5,
        6,
        7,
        12,
        13,
        14,
        15
    );

    /// <summary>
    /// Packs row-major source[rowStart..rowStart+rowLen, kStart..kStart+kLen] into panelWidth-wide
    /// contiguous FP32 micro-panels ordered [panel, depth, lane] with zero padding on partial tails.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void PackRowMajorTransposedPanels<TStorage>(
        ReadOnlySpan<TStorage> source,
        int sourceStride,
        int rowStart,
        int rowLen,
        int kStart,
        int kLen,
        int panelWidth,
        Span<float> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdGemmTransposedScalarPacking.RequireTransposedSourceBounds(
            source.Length,
            sourceStride,
            rowStart,
            rowLen,
            kStart,
            kLen
        );
        SimdGemmScalarPacking.RequirePackedExtent(destination.Length, rowLen, kLen, panelWidth, nameof(destination));
        if (
            Vector512.IsHardwareAccelerated
            && kLen >= 8
            && (panelWidth == SimdGemmTileSizes.WideMr || panelWidth == SimdGemmTileSizes.WideNr)
        )
        {
            PackWideTransposed(source, sourceStride, rowStart, rowLen, kStart, kLen, panelWidth, destination);
            return;
        }

        SimdGemmTransposedScalarPacking.PackTransposedScalar(
            source,
            sourceStride,
            rowStart,
            rowLen,
            kStart,
            kLen,
            panelWidth,
            destination
        );
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PackWideTransposed<TStorage>(
        ReadOnlySpan<TStorage> source,
        int sourceStride,
        int rowStart,
        int rowLen,
        int kStart,
        int kLen,
        int panelWidth,
        Span<float> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int panelStride = kLen * panelWidth;
        int panelCount = (rowLen + panelWidth - 1) / panelWidth;
        int depthBlocksEnd = kLen - (kLen % 8);
        ref float dstRef = ref MemoryMarshal.GetReference(destination);
        for (int panel = 0; panel < panelCount; panel++)
        {
            int panelRowBase = rowStart + (panel * panelWidth);
            int lanes = Math.Min(panelWidth, rowLen - (panel * panelWidth));
            int panelDstBase = panel * panelStride;
            int sub = 0;
            for (; sub + 8 <= lanes; sub += 8)
            {
                for (int depth = 0; depth < depthBlocksEnd; depth += 8)
                {
                    Transpose8x8AndStore(
                        source,
                        sourceStride,
                        panelRowBase + sub,
                        kStart + depth,
                        ref dstRef,
                        (nuint)(panelDstBase + (depth * panelWidth) + sub),
                        panelWidth
                    );
                }

                if (depthBlocksEnd < kLen)
                {
                    PackEightRowDepthTail(
                        source,
                        sourceStride,
                        panelRowBase + sub,
                        kStart + depthBlocksEnd,
                        kLen - depthBlocksEnd,
                        panelWidth,
                        ref dstRef,
                        panelDstBase + (depthBlocksEnd * panelWidth) + sub
                    );
                }
            }

            if (sub < lanes)
            {
                SimdGemmTransposedScalarPacking.PackPanelTailRows(
                    source,
                    sourceStride,
                    panelRowBase,
                    sub,
                    lanes,
                    kStart,
                    kLen,
                    panelWidth,
                    ref dstRef,
                    panelDstBase
                );
            }

            if (lanes < panelWidth)
            {
                SimdGemmTransposedScalarPacking.ZeroPadPanelLanes(ref dstRef, panelDstBase, lanes, panelWidth, kLen);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Transpose8x8AndStore<TStorage>(
        ReadOnlySpan<TStorage> source,
        int sourceStride,
        int firstRow,
        int firstDepth,
        ref float dstRef,
        nuint dstBase,
        int panelWidth
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int rowBase = (firstRow * sourceStride) + firstDepth;
        Vector256<float> row0 = SimdGemmPacking.LoadWide8(source, rowBase);
        Vector256<float> row1 = SimdGemmPacking.LoadWide8(source, rowBase + sourceStride);
        Vector256<float> row2 = SimdGemmPacking.LoadWide8(source, rowBase + (sourceStride * 2));
        Vector256<float> row3 = SimdGemmPacking.LoadWide8(source, rowBase + (sourceStride * 3));
        Vector256<float> row4 = SimdGemmPacking.LoadWide8(source, rowBase + (sourceStride * 4));
        Vector256<float> row5 = SimdGemmPacking.LoadWide8(source, rowBase + (sourceStride * 5));
        Vector256<float> row6 = SimdGemmPacking.LoadWide8(source, rowBase + (sourceStride * 6));
        Vector256<float> row7 = SimdGemmPacking.LoadWide8(source, rowBase + (sourceStride * 7));

        Vector512<float> pair01 = Vector512.Shuffle(Vector512.Create(row0, row1), InterleavePairs);
        Vector512<float> pair23 = Vector512.Shuffle(Vector512.Create(row2, row3), InterleavePairs);
        Vector512<float> pair45 = Vector512.Shuffle(Vector512.Create(row4, row5), InterleavePairs);
        Vector512<float> pair67 = Vector512.Shuffle(Vector512.Create(row6, row7), InterleavePairs);

        Vector512<float> quad0 = Vector512.Shuffle(
            Vector512.Create(pair01.GetLower(), pair23.GetLower()),
            InterleaveQuads
        );
        Vector512<float> quad1 = Vector512.Shuffle(
            Vector512.Create(pair01.GetUpper(), pair23.GetUpper()),
            InterleaveQuads
        );
        Vector512<float> quad2 = Vector512.Shuffle(
            Vector512.Create(pair45.GetLower(), pair67.GetLower()),
            InterleaveQuads
        );
        Vector512<float> quad3 = Vector512.Shuffle(
            Vector512.Create(pair45.GetUpper(), pair67.GetUpper()),
            InterleaveQuads
        );

        Vector512<float> col01 = Vector512.Shuffle(
            Vector512.Create(quad0.GetLower(), quad2.GetLower()),
            InterleaveOctets
        );
        Vector512<float> col23 = Vector512.Shuffle(
            Vector512.Create(quad0.GetUpper(), quad2.GetUpper()),
            InterleaveOctets
        );
        Vector512<float> col45 = Vector512.Shuffle(
            Vector512.Create(quad1.GetLower(), quad3.GetLower()),
            InterleaveOctets
        );
        Vector512<float> col67 = Vector512.Shuffle(
            Vector512.Create(quad1.GetUpper(), quad3.GetUpper()),
            InterleaveOctets
        );

        if (panelWidth == 8)
        {
            col01.StoreUnsafe(ref dstRef, dstBase);
            col23.StoreUnsafe(ref dstRef, dstBase + 16);
            col45.StoreUnsafe(ref dstRef, dstBase + 32);
            col67.StoreUnsafe(ref dstRef, dstBase + 48);
            return;
        }

        nuint stride = (nuint)panelWidth;
        col01.GetLower().StoreUnsafe(ref dstRef, dstBase);
        col01.GetUpper().StoreUnsafe(ref dstRef, dstBase + stride);
        col23.GetLower().StoreUnsafe(ref dstRef, dstBase + (stride * 2));
        col23.GetUpper().StoreUnsafe(ref dstRef, dstBase + (stride * 3));
        col45.GetLower().StoreUnsafe(ref dstRef, dstBase + (stride * 4));
        col45.GetUpper().StoreUnsafe(ref dstRef, dstBase + (stride * 5));
        col67.GetLower().StoreUnsafe(ref dstRef, dstBase + (stride * 6));
        col67.GetUpper().StoreUnsafe(ref dstRef, dstBase + (stride * 7));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackEightRowDepthTail<TStorage>(
        ReadOnlySpan<TStorage> source,
        int sourceStride,
        int firstRow,
        int firstDepth,
        int remDepth,
        int panelWidth,
        ref float dstRef,
        int dstBase
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        for (int depth = 0; depth < remDepth; depth++)
        {
            nint dstOffset = dstBase + (depth * panelWidth);
            int depthCol = firstDepth + depth;
            for (int lane = 0; lane < 8; lane++)
            {
                Unsafe.Add(ref dstRef, dstOffset + lane) = SimdFloatingStorage<TStorage>.Load(
                    source[((firstRow + lane) * sourceStride) + depthCol]
                );
            }
        }
    }
}

/// <summary>Checked scalar fallback and source-extent guards for transposed row-major panel packing.</summary>
internal static class SimdGemmTransposedScalarPacking
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void PackTransposedScalar<TStorage>(
        ReadOnlySpan<TStorage> source,
        int sourceStride,
        int rowStart,
        int rowLen,
        int kStart,
        int kLen,
        int panelWidth,
        Span<float> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireTransposedSourceBounds(source.Length, sourceStride, rowStart, rowLen, kStart, kLen);
        SimdGemmScalarPacking.RequirePackedExtent(destination.Length, rowLen, kLen, panelWidth, nameof(destination));
        int panelStride = checked(kLen * panelWidth);
        int panelCount = checked(rowLen + panelWidth - 1) / panelWidth;
        ref float dstRef = ref MemoryMarshal.GetReference(destination);
        for (int panel = 0; panel < panelCount; panel++)
        {
            int panelRowBase = rowStart + (panel * panelWidth);
            int lanes = Math.Min(panelWidth, rowLen - (panel * panelWidth));
            int panelDstBase = panel * panelStride;
            PackPanelTailRows(
                source,
                sourceStride,
                panelRowBase,
                0,
                lanes,
                kStart,
                kLen,
                panelWidth,
                ref dstRef,
                panelDstBase
            );
            ZeroPadPanelLanes(ref dstRef, panelDstBase, lanes, panelWidth, kLen);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void PackPanelTailRows<TStorage>(
        ReadOnlySpan<TStorage> source,
        int sourceStride,
        int panelRowBase,
        int startLane,
        int endLane,
        int kStart,
        int kLen,
        int panelWidth,
        ref float dstRef,
        int panelDstBase
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        for (int lane = startLane; lane < endLane; lane++)
        {
            int srcRowBase = ((panelRowBase + lane) * sourceStride) + kStart;
            nint dstLaneBase = panelDstBase + lane;
            for (int depth = 0; depth < kLen; depth++)
            {
                Unsafe.Add(ref dstRef, dstLaneBase + (depth * panelWidth)) = SimdFloatingStorage<TStorage>.Load(
                    source[srcRowBase + depth]
                );
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void ZeroPadPanelLanes(ref float dstRef, int panelDstBase, int startLane, int panelWidth, int kLen)
    {
        for (int depth = 0; depth < kLen; depth++)
        {
            nint dstOffset = panelDstBase + (depth * panelWidth);
            for (int lane = startLane; lane < panelWidth; lane++)
            {
                Unsafe.Add(ref dstRef, dstOffset + lane) = 0.0F;
            }
        }
    }

    internal static void RequireTransposedSourceBounds(
        int sourceLength,
        int sourceStride,
        int rowStart,
        int rowLen,
        int kStart,
        int kLen
    )
    {
        if (
            rowStart < 0
            || rowLen <= 0
            || kStart < 0
            || kLen <= 0
            || sourceStride < checked((long)kStart + kLen)
            || checked((long)(rowStart + rowLen) * sourceStride) > sourceLength
        )
        {
            throw new ArgumentException("GEMM transposed pack source range exceeds input buffer bounds.");
        }
    }
}
