using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>
/// Wide AVX-512 FP32 FMA microkernels (Vector512.FusedMultiplyAdd) keeping strictly ascending
/// reduction order per output cell.
/// </summary>
internal static class SimdGemmMicroKernels
{
    /// <summary>Wide 8x32 FP32 FMA microkernel using 16 ZMM accumulators (fits 32-ZMM register file).</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void AccumulateWide8x32(
        ReadOnlySpan<float> aPanel,
        ReadOnlySpan<float> bPanel,
        Span<float> destination,
        int cRowOffset,
        int cColOffset,
        int cStride,
        int kLen,
        bool overwrite
    )
    {
        SimdGemmMicroKernelSupport.RequireWide8x32Bounds(
            aPanel.Length,
            bPanel.Length,
            destination.Length,
            cRowOffset,
            cColOffset,
            cStride,
            kLen
        );
        ref float aRef = ref MemoryMarshal.GetReference(aPanel);
        ref float bRef = ref MemoryMarshal.GetReference(bPanel);
        ref float cRef = ref MemoryMarshal.GetReference(destination);
        nuint stride = (nuint)cStride;
        nuint rowBase = ((nuint)cRowOffset * stride) + (nuint)cColOffset;
        Vector512<float> c00 = default,
            c01 = default,
            c10 = default,
            c11 = default;
        Vector512<float> c20 = default,
            c21 = default,
            c30 = default,
            c31 = default;
        Vector512<float> c40 = default,
            c41 = default,
            c50 = default,
            c51 = default;
        Vector512<float> c60 = default,
            c61 = default,
            c70 = default,
            c71 = default;
        if (!overwrite)
        {
            LoadRow(ref cRef, rowBase, out c00, out c01);
            LoadRow(ref cRef, rowBase + stride, out c10, out c11);
            LoadRow(ref cRef, rowBase + (stride * 2), out c20, out c21);
            LoadRow(ref cRef, rowBase + (stride * 3), out c30, out c31);
            LoadRow(ref cRef, rowBase + (stride * 4), out c40, out c41);
            LoadRow(ref cRef, rowBase + (stride * 5), out c50, out c51);
            LoadRow(ref cRef, rowBase + (stride * 6), out c60, out c61);
            LoadRow(ref cRef, rowBase + (stride * 7), out c70, out c71);
        }

        for (int depth = 0; depth < kLen; depth++)
        {
            nuint bIdx = (nuint)(depth * 32);
            nint aIdx = depth * 8;
            Vector512<float> b0 = Vector512.LoadUnsafe(ref bRef, bIdx);
            Vector512<float> b1 = Vector512.LoadUnsafe(ref bRef, bIdx + 16);
            FmaRow(ref c00, ref c01, b0, b1, Unsafe.Add(ref aRef, aIdx));
            FmaRow(ref c10, ref c11, b0, b1, Unsafe.Add(ref aRef, aIdx + 1));
            FmaRow(ref c20, ref c21, b0, b1, Unsafe.Add(ref aRef, aIdx + 2));
            FmaRow(ref c30, ref c31, b0, b1, Unsafe.Add(ref aRef, aIdx + 3));
            FmaRow(ref c40, ref c41, b0, b1, Unsafe.Add(ref aRef, aIdx + 4));
            FmaRow(ref c50, ref c51, b0, b1, Unsafe.Add(ref aRef, aIdx + 5));
            FmaRow(ref c60, ref c61, b0, b1, Unsafe.Add(ref aRef, aIdx + 6));
            FmaRow(ref c70, ref c71, b0, b1, Unsafe.Add(ref aRef, aIdx + 7));
        }

        StoreRow(ref cRef, rowBase, c00, c01);
        StoreRow(ref cRef, rowBase + stride, c10, c11);
        StoreRow(ref cRef, rowBase + (stride * 2), c20, c21);
        StoreRow(ref cRef, rowBase + (stride * 3), c30, c31);
        StoreRow(ref cRef, rowBase + (stride * 4), c40, c41);
        StoreRow(ref cRef, rowBase + (stride * 5), c50, c51);
        StoreRow(ref cRef, rowBase + (stride * 6), c60, c61);
        StoreRow(ref cRef, rowBase + (stride * 7), c70, c71);
    }

    /// <summary>Wide edge microkernel for mRows in 1..8 and nCols in 1..32.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void AccumulateWideEdge(
        ReadOnlySpan<float> aPanel,
        ReadOnlySpan<float> bPanel,
        Span<float> destination,
        int mRows,
        int nCols,
        int cRowOffset,
        int cColOffset,
        int cStride,
        int kLen,
        bool overwrite
    )
    {
        SimdGemmMicroKernelSupport.RequireMicroKernelBounds(
            aPanel.Length,
            bPanel.Length,
            destination.Length,
            mRows,
            nCols,
            cRowOffset,
            cColOffset,
            cStride,
            kLen,
            aStride: SimdGemmTileSizes.WideMr,
            bStride: SimdGemmTileSizes.WideNr
        );
        if (nCols == 32)
        {
            AccumulateWideRows(
                aPanel,
                bPanel,
                destination,
                mRows,
                cRowOffset,
                cColOffset,
                cStride,
                kLen,
                overwrite,
                wide32: true
            );
            return;
        }

        int col = 0;
        if (nCols >= 16)
        {
            AccumulateWideRows(
                aPanel,
                bPanel,
                destination,
                mRows,
                cRowOffset,
                cColOffset,
                cStride,
                kLen,
                overwrite,
                wide32: false
            );
            col = 16;
        }

        if (col < nCols)
        {
            SimdGemmMicroKernelSupport.AccumulateScalarBlock(
                aPanel,
                bPanel,
                destination,
                mRows,
                col,
                nCols,
                SimdGemmTileSizes.WideMr,
                SimdGemmTileSizes.WideNr,
                cRowOffset,
                cColOffset,
                cStride,
                kLen,
                overwrite
            );
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void LoadRow(ref float cRef, nuint offset, out Vector512<float> low, out Vector512<float> high)
    {
        low = Vector512.LoadUnsafe(ref cRef, offset);
        high = Vector512.LoadUnsafe(ref cRef, offset + 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FmaRow(
        ref Vector512<float> low,
        ref Vector512<float> high,
        Vector512<float> b0,
        Vector512<float> b1,
        float scalar
    )
    {
        Vector512<float> broadcast = Vector512.Create(scalar);
        low = Vector512.FusedMultiplyAdd(b0, broadcast, low);
        high = Vector512.FusedMultiplyAdd(b1, broadcast, high);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreRow(ref float cRef, nuint offset, Vector512<float> low, Vector512<float> high)
    {
        low.StoreUnsafe(ref cRef, offset);
        high.StoreUnsafe(ref cRef, offset + 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateWideRows(
        ReadOnlySpan<float> aPanel,
        ReadOnlySpan<float> bPanel,
        Span<float> destination,
        int mRows,
        int cRowOffset,
        int cColOffset,
        int cStride,
        int kLen,
        bool overwrite,
        bool wide32
    )
    {
        ref float aRef = ref MemoryMarshal.GetReference(aPanel);
        ref float bRef = ref MemoryMarshal.GetReference(bPanel);
        ref float cRef = ref MemoryMarshal.GetReference(destination);
        for (int row = 0; row < mRows; row++)
        {
            nuint rowOffset = ((nuint)(cRowOffset + row) * (nuint)cStride) + (nuint)cColOffset;
            Vector512<float> acc0 = overwrite ? Vector512<float>.Zero : Vector512.LoadUnsafe(ref cRef, rowOffset);
            Vector512<float> acc1 =
                wide32 && !overwrite ? Vector512.LoadUnsafe(ref cRef, rowOffset + 16) : Vector512<float>.Zero;
            for (int depth = 0; depth < kLen; depth++)
            {
                nuint bIdx = (nuint)(depth * 32);
                Vector512<float> aVal = Vector512.Create(Unsafe.Add(ref aRef, (depth * 8) + row));
                acc0 = Vector512.FusedMultiplyAdd(Vector512.LoadUnsafe(ref bRef, bIdx), aVal, acc0);
                if (wide32)
                {
                    acc1 = Vector512.FusedMultiplyAdd(Vector512.LoadUnsafe(ref bRef, bIdx + 16), aVal, acc1);
                }
            }

            acc0.StoreUnsafe(ref cRef, rowOffset);
            if (wide32)
            {
                acc1.StoreUnsafe(ref cRef, rowOffset + 16);
            }
        }
    }
}
