using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>
/// Per-worker macro-tile loop for row-partitioned blocked FP32 FMA forward and input-gradient GEMM.
/// </summary>
internal static class SimdGemmRowBlockedDriver
{
    /// <summary>Zero-allocation per-owner slice used by PreparedProjectionRows and row-partitioned drivers.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ExecuteOwnerSlice<TStorage>(
        ReadOnlySpan<TStorage> left,
        int rowCount,
        int sharedDimension,
        ReadOnlySpan<TStorage> right,
        int colCount,
        ReadOnlySpan<TStorage> bias,
        Span<TStorage> destination,
        int owner,
        int owners,
        bool rightIsTransposed,
        bool useWide,
        SimdGemmWorkerBuffers buffers
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdGemmRowBlockedExecution.ValidateRowGemmEntry(
            left.Length,
            rowCount,
            sharedDimension,
            right.Length,
            colCount,
            bias.Length,
            destination.Length,
            maximumDegree: 0
        );
        ValidateOwnerAndBuffers(owner, owners, buffers);
        int firstRow = checked((int)((long)rowCount * owner / owners));
        int endRow = checked((int)((long)rowCount * (owner + 1) / owners));
        if (firstRow >= endRow)
        {
            return;
        }

        ExecuteRowRange(
            left,
            sharedDimension,
            right,
            colCount,
            bias,
            destination,
            firstRow,
            endRow,
            rightIsTransposed,
            useWide,
            buffers
        );
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ExecuteRowRange<TStorage>(
        ReadOnlySpan<TStorage> left,
        int sharedDimension,
        ReadOnlySpan<TStorage> right,
        int colCount,
        ReadOnlySpan<TStorage> bias,
        Span<TStorage> destination,
        int firstRow,
        int endRow,
        bool rightIsTransposed,
        bool useWide,
        SimdGemmWorkerBuffers buffers
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int mr = useWide ? SimdGemmTileSizes.WideMr : SimdGemmTileSizes.PortableMr;
        int nr = useWide ? SimdGemmTileSizes.WideNr : SimdGemmTileSizes.PortableNr;
        bool singleDepthPanel = sharedDimension <= SimdGemmTileSizes.Kc;
        for (int rowStart = firstRow; rowStart < endRow; rowStart += SimdGemmTileSizes.Mc)
        {
            int rowLen = Math.Min(SimdGemmTileSizes.Mc, endRow - rowStart);
            if (singleDepthPanel)
            {
                SimdGemmTransposedPacking.PackRowMajorTransposedPanels(
                    left,
                    sharedDimension,
                    rowStart,
                    rowLen,
                    0,
                    sharedDimension,
                    mr,
                    buffers.APack
                );
            }

            for (int colStart = 0; colStart < colCount; colStart += SimdGemmTileSizes.Nc)
            {
                int colLen = Math.Min(SimdGemmTileSizes.Nc, colCount - colStart);
                ExecuteDepthPanels(
                    left,
                    sharedDimension,
                    right,
                    colCount,
                    rowStart,
                    rowLen,
                    colStart,
                    colLen,
                    mr,
                    nr,
                    rightIsTransposed,
                    useWide,
                    singleDepthPanel,
                    buffers
                );
                SimdGemmTileEpilogue.StoreTile(
                    buffers.CScratch,
                    rowLen,
                    colLen,
                    bias,
                    colStart,
                    destination,
                    rowStart,
                    colCount,
                    useWide
                );
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ExecuteDepthPanels<TStorage>(
        ReadOnlySpan<TStorage> left,
        int sharedDimension,
        ReadOnlySpan<TStorage> right,
        int colCount,
        int rowStart,
        int rowLen,
        int colStart,
        int colLen,
        int mr,
        int nr,
        bool rightIsTransposed,
        bool useWide,
        bool singleDepthPanel,
        SimdGemmWorkerBuffers buffers
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        for (int depthStart = 0; depthStart < sharedDimension; depthStart += SimdGemmTileSizes.Kc)
        {
            int depthLen = Math.Min(SimdGemmTileSizes.Kc, sharedDimension - depthStart);
            if (!singleDepthPanel)
            {
                SimdGemmTransposedPacking.PackRowMajorTransposedPanels(
                    left,
                    sharedDimension,
                    rowStart,
                    rowLen,
                    depthStart,
                    depthLen,
                    mr,
                    buffers.APack
                );
            }

            if (rightIsTransposed)
            {
                SimdGemmTransposedPacking.PackRowMajorTransposedPanels(
                    right,
                    sharedDimension,
                    colStart,
                    colLen,
                    depthStart,
                    depthLen,
                    nr,
                    buffers.BPack
                );
            }
            else
            {
                SimdGemmPacking.PackBatchMajorPanels(
                    right,
                    colCount,
                    depthStart,
                    depthLen,
                    colStart,
                    colLen,
                    nr,
                    buffers.BPack
                );
            }

            SimdGemmBlockedExecution.ExecuteMacroTile(
                buffers.APack,
                buffers.BPack,
                buffers.CScratch,
                m0: 0,
                rowLen,
                n0: 0,
                colLen,
                cStride: colLen,
                depthLen,
                mr,
                nr,
                overwrite: depthStart == 0,
                useWide: useWide
            );
        }
    }

    private static void ValidateOwnerAndBuffers(int owner, int owners, SimdGemmWorkerBuffers buffers)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(owners, 1);
        if ((uint)owner >= (uint)owners)
        {
            throw new ArgumentOutOfRangeException(nameof(owner), "Worker owner index is out of range.");
        }

        if (
            buffers.APack.Length < SimdGemmTileSizes.APackFloats
            || buffers.BPack.Length < SimdGemmTileSizes.BPackFloats
            || buffers.CScratch.Length < SimdGemmTileSizes.CScratchFloats
        )
        {
            throw new ArgumentException("GEMM worker scratch buffers are smaller than declared tile sizes.");
        }
    }
}
