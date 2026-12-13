using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>
/// Shared checked-arithmetic bounds guards and scalar-tail FP32 FMA micro-kernel used by both
/// wide AVX-512 and portable Vector&lt;float&gt; blocked GEMM kernels.
/// </summary>
internal static class SimdGemmMicroKernelSupport
{
    /// <summary>Scalar FP32 FMA micro-kernel tail (MathF.FusedMultiplyAdd) in strictly ascending depth order.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void AccumulateScalarBlock(
        ReadOnlySpan<float> aPanel,
        ReadOnlySpan<float> bPanel,
        Span<float> destination,
        int mRows,
        int startCol,
        int endCol,
        int aStride,
        int bStride,
        int cRowOffset,
        int cColOffset,
        int cStride,
        int kLen,
        bool overwrite
    )
    {
        RequireScalarBlockBounds(
            aPanel.Length,
            bPanel.Length,
            destination.Length,
            mRows,
            startCol,
            endCol,
            aStride,
            bStride,
            cRowOffset,
            cColOffset,
            cStride,
            kLen
        );
        ref float aRef = ref MemoryMarshal.GetReference(aPanel);
        ref float bRef = ref MemoryMarshal.GetReference(bPanel);
        ref float cRef = ref MemoryMarshal.GetReference(destination);
        for (int row = 0; row < mRows; row++)
        {
            nint rowBase = ((nint)(cRowOffset + row) * cStride) + cColOffset;
            for (int col = startCol; col < endCol; col++)
            {
                float acc = overwrite ? 0.0F : Unsafe.Add(ref cRef, rowBase + col);
                for (int depth = 0; depth < kLen; depth++)
                {
                    float aVal = Unsafe.Add(ref aRef, (depth * aStride) + row);
                    float bVal = Unsafe.Add(ref bRef, (depth * bStride) + col);
                    acc = MathF.FusedMultiplyAdd(bVal, aVal, acc);
                }

                Unsafe.Add(ref cRef, rowBase + col) = acc;
            }
        }
    }

    internal static void RequireWide8x32Bounds(
        int aLength,
        int bLength,
        int cLength,
        int cRowOffset,
        int cColOffset,
        int cStride,
        int kLen
    )
    {
        RequireMicroKernelBounds(
            aLength,
            bLength,
            cLength,
            SimdGemmTileSizes.WideMr,
            SimdGemmTileSizes.WideNr,
            cRowOffset,
            cColOffset,
            cStride,
            kLen,
            SimdGemmTileSizes.WideMr,
            SimdGemmTileSizes.WideNr
        );
    }

    internal static void RequireMicroKernelBounds(
        int aLength,
        int bLength,
        int cLength,
        int mRows,
        int nCols,
        int cRowOffset,
        int cColOffset,
        int cStride,
        int kLen,
        int aStride,
        int bStride
    )
    {
        RequirePanelExtents(aLength, bLength, mRows, nCols, kLen, aStride, bStride);
        RequireDestinationExtents(cLength, mRows, nCols, cRowOffset, cColOffset, cStride);
    }

    private static void RequireScalarBlockBounds(
        int aLength,
        int bLength,
        int cLength,
        int mRows,
        int startCol,
        int endCol,
        int aStride,
        int bStride,
        int cRowOffset,
        int cColOffset,
        int cStride,
        int kLen
    )
    {
        if (startCol < 0 || startCol >= endCol)
        {
            throw new ArgumentException("GEMM scalar block column range is invalid.");
        }

        RequireMicroKernelBounds(
            aLength,
            bLength,
            cLength,
            mRows,
            endCol,
            cRowOffset,
            cColOffset,
            cStride,
            kLen,
            aStride,
            bStride
        );
    }

    private static void RequirePanelExtents(
        int aLength,
        int bLength,
        int mRows,
        int nCols,
        int kLen,
        int aStride,
        int bStride
    )
    {
        if (kLen <= 0 || mRows <= 0 || mRows > aStride || nCols <= 0 || nCols > bStride)
        {
            throw new ArgumentException("GEMM microkernel panel dimensions are invalid.");
        }

        if (aLength < checked((long)kLen * aStride) || bLength < checked((long)kLen * bStride))
        {
            throw new ArgumentException("GEMM microkernel packed panel is too small.");
        }
    }

    private static void RequireDestinationExtents(
        int cLength,
        int mRows,
        int nCols,
        int cRowOffset,
        int cColOffset,
        int cStride
    )
    {
        if (
            cRowOffset < 0
            || cColOffset < 0
            || cStride < checked(cColOffset + nCols)
            || checked(((long)(cRowOffset + mRows - 1) * cStride) + cColOffset + nCols) > cLength
        )
        {
            throw new ArgumentException("GEMM microkernel destination extents exceed buffer bounds.");
        }
    }
}
