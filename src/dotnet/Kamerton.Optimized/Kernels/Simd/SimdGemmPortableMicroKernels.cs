using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Portable Vector&lt;float&gt; FP32 FMA micro-kernels (Vector.FusedMultiplyAdd).</summary>
internal static class SimdGemmPortableMicroKernels
{
    /// <summary>Portable Vector&lt;float&gt; 4x(2*LaneCount) FP32 FMA micro-kernel for non-512-bit hosts.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void AccumulatePortableTile(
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
        int laneCount = Vector<float>.Count;
        int nr = laneCount * 2;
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
            aStride: SimdGemmTileSizes.PortableMr,
            bStride: nr
        );
        if (mRows == SimdGemmTileSizes.PortableMr && nCols == nr)
        {
            AccumulatePortable4x2W(
                aPanel,
                bPanel,
                destination,
                cRowOffset,
                cColOffset,
                cStride,
                kLen,
                laneCount,
                overwrite
            );
            return;
        }

        int col = 0;
        for (; col + laneCount <= nCols; col += laneCount)
        {
            AccumulatePortableStrip(
                aPanel,
                bPanel,
                destination,
                mRows,
                col,
                nr,
                cRowOffset,
                cColOffset,
                cStride,
                kLen,
                overwrite
            );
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
                SimdGemmTileSizes.PortableMr,
                nr,
                cRowOffset,
                cColOffset,
                cStride,
                kLen,
                overwrite
            );
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulatePortable4x2W(
        ReadOnlySpan<float> aPanel,
        ReadOnlySpan<float> bPanel,
        Span<float> destination,
        int cRowOffset,
        int cColOffset,
        int cStride,
        int kLen,
        int laneCount,
        bool overwrite
    )
    {
        int nr = laneCount * 2;
        int r0 = (cRowOffset * cStride) + cColOffset;
        int r1 = r0 + cStride;
        int r2 = r1 + cStride;
        int r3 = r2 + cStride;
        Vector<float> c00 = Vector<float>.Zero;
        Vector<float> c01 = Vector<float>.Zero;
        Vector<float> c10 = Vector<float>.Zero;
        Vector<float> c11 = Vector<float>.Zero;
        Vector<float> c20 = Vector<float>.Zero;
        Vector<float> c21 = Vector<float>.Zero;
        Vector<float> c30 = Vector<float>.Zero;
        Vector<float> c31 = Vector<float>.Zero;
        if (!overwrite)
        {
            c00 = new Vector<float>(destination[r0..]);
            c01 = new Vector<float>(destination[(r0 + laneCount)..]);
            c10 = new Vector<float>(destination[r1..]);
            c11 = new Vector<float>(destination[(r1 + laneCount)..]);
            c20 = new Vector<float>(destination[r2..]);
            c21 = new Vector<float>(destination[(r2 + laneCount)..]);
            c30 = new Vector<float>(destination[r3..]);
            c31 = new Vector<float>(destination[(r3 + laneCount)..]);
        }

        for (int depth = 0; depth < kLen; depth++)
        {
            int bIdx = depth * nr;
            int aIdx = depth * SimdGemmTileSizes.PortableMr;
            Vector<float> b0 = new(bPanel[bIdx..]);
            Vector<float> b1 = new(bPanel[(bIdx + laneCount)..]);
            Vector<float> a0 = new(aPanel[aIdx]);
            c00 = Vector.FusedMultiplyAdd(b0, a0, c00);
            c01 = Vector.FusedMultiplyAdd(b1, a0, c01);
            Vector<float> a1 = new(aPanel[aIdx + 1]);
            c10 = Vector.FusedMultiplyAdd(b0, a1, c10);
            c11 = Vector.FusedMultiplyAdd(b1, a1, c11);
            Vector<float> a2 = new(aPanel[aIdx + 2]);
            c20 = Vector.FusedMultiplyAdd(b0, a2, c20);
            c21 = Vector.FusedMultiplyAdd(b1, a2, c21);
            Vector<float> a3 = new(aPanel[aIdx + 3]);
            c30 = Vector.FusedMultiplyAdd(b0, a3, c30);
            c31 = Vector.FusedMultiplyAdd(b1, a3, c31);
        }

        c00.CopyTo(destination[r0..]);
        c01.CopyTo(destination[(r0 + laneCount)..]);
        c10.CopyTo(destination[r1..]);
        c11.CopyTo(destination[(r1 + laneCount)..]);
        c20.CopyTo(destination[r2..]);
        c21.CopyTo(destination[(r2 + laneCount)..]);
        c30.CopyTo(destination[r3..]);
        c31.CopyTo(destination[(r3 + laneCount)..]);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulatePortableStrip(
        ReadOnlySpan<float> aPanel,
        ReadOnlySpan<float> bPanel,
        Span<float> destination,
        int mRows,
        int col,
        int nr,
        int cRowOffset,
        int cColOffset,
        int cStride,
        int kLen,
        bool overwrite
    )
    {
        for (int row = 0; row < mRows; row++)
        {
            int dstOffset = ((cRowOffset + row) * cStride) + cColOffset + col;
            Vector<float> acc = overwrite ? Vector<float>.Zero : new Vector<float>(destination[dstOffset..]);
            for (int depth = 0; depth < kLen; depth++)
            {
                Vector<float> aVal = new(aPanel[(depth * SimdGemmTileSizes.PortableMr) + row]);
                acc = Vector.FusedMultiplyAdd(new Vector<float>(bPanel[((depth * nr) + col)..]), aVal, acc);
            }

            acc.CopyTo(destination[dstOffset..]);
        }
    }
}
