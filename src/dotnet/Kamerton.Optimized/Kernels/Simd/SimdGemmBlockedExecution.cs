using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Cache-blocked FP32 FMA weight-gradient accumulation preserving strictly ascending batch order.</summary>
internal static class SimdGemmBlockedExecution
{
    /// <summary>Returns whether weight-gradient extents admit the packed cache-blocked FMA path.</summary>
    internal static bool ShouldUseBlockedWeightGradient(int batchSize, int outputWidth) =>
        batchSize >= SimdGemmTileSizes.BlockedBatchThreshold && outputWidth >= 2;

    /// <summary>
    /// Computes dW[O, I] (+= or =) dy^T[O, B] * X[B, I] and optional db[O] over independent output-row workers
    /// with strictly ascending batch-panel order k0 = 0, Kc, 2*Kc, ... per output cell.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void AccumulateWeightGradients<TStorage>(
        ReadOnlyMemory<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlyMemory<TStorage> resultGradient,
        int outputWidth,
        Memory<float> weightGradient,
        Memory<float> biasGradient,
        int maximumDegree,
        bool overwrite,
        SimdGemmWorkspace? workspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        AccumulateWeightGradientsWithWidth(
            input,
            batchSize,
            inputWidth,
            resultGradient,
            outputWidth,
            weightGradient,
            biasGradient,
            maximumDegree,
            overwrite,
            useWide: SimdFloatVector.UseWide,
            workspace: workspace
        );
    }

    /// <summary>Width-selectable entry point so tests exercise the portable Vector&lt;float&gt; path.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void AccumulateWeightGradientsWithWidth<TStorage>(
        ReadOnlyMemory<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlyMemory<TStorage> resultGradient,
        int outputWidth,
        Memory<float> weightGradient,
        Memory<float> biasGradient,
        int maximumDegree,
        bool overwrite,
        bool useWide,
        SimdGemmWorkspace? workspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ValidateEntryArguments(
            input.Length,
            batchSize,
            inputWidth,
            resultGradient.Length,
            outputWidth,
            weightGradient.Length,
            biasGradient.Length,
            maximumDegree
        );
        int owners = ParallelRowExecution.EffectiveDegree(outputWidth, maximumDegree);
        using SimdGemmBufferLease lease = SimdGemmWorkspace.Acquire(workspace, owners);
        SimdGemmWorkerBuffers[] workerBuffers = lease.Workers;
        lease.RunOwners(owners, owner =>
        {
            int firstFeature = checked((int)((long)outputWidth * owner / owners));
            int endFeature = checked((int)((long)outputWidth * (owner + 1) / owners));
            SimdGemmWorkerBuffers buffers = workerBuffers[owner];
            AccumulateFeatureRange(
                input.Span,
                batchSize,
                inputWidth,
                resultGradient.Span,
                outputWidth,
                weightGradient.Span,
                biasGradient.Span,
                firstFeature,
                endFeature,
                overwrite,
                useWide,
                buffers.APack,
                buffers.BPack
            );
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateFeatureRange<TStorage>(
        ReadOnlySpan<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlySpan<TStorage> resultGradient,
        int outputWidth,
        Span<float> weightGradient,
        Span<float> biasGradient,
        int firstFeature,
        int endFeature,
        bool overwrite,
        bool useWide,
        Span<float> aPack,
        Span<float> bPack
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int mr = useWide ? SimdGemmTileSizes.WideMr : SimdGemmTileSizes.PortableMr;
        int nr = useWide ? SimdGemmTileSizes.WideNr : SimdGemmTileSizes.PortableNr;
        bool includeBias = !biasGradient.IsEmpty;
        for (int m0 = firstFeature; m0 < endFeature; m0 += SimdGemmTileSizes.Mc)
        {
            int mLen = Math.Min(SimdGemmTileSizes.Mc, endFeature - m0);
            for (int k0 = 0; k0 < batchSize; k0 += SimdGemmTileSizes.Kc)
            {
                int kLen = Math.Min(SimdGemmTileSizes.Kc, batchSize - k0);
                bool firstOverwrite = overwrite && k0 == 0;
                SimdGemmPacking.PackBatchMajorPanels(resultGradient, outputWidth, k0, kLen, m0, mLen, mr, aPack);
                if (includeBias)
                {
                    SimdGemmPacking.AccumulateBiasFromPackedA(
                        aPack,
                        mLen,
                        kLen,
                        mr,
                        biasGradient.Slice(m0, mLen),
                        firstOverwrite
                    );
                }

                for (int n0 = 0; n0 < inputWidth; n0 += SimdGemmTileSizes.Nc)
                {
                    int nLen = Math.Min(SimdGemmTileSizes.Nc, inputWidth - n0);
                    SimdGemmPacking.PackBatchMajorPanels(input, inputWidth, k0, kLen, n0, nLen, nr, bPack);
                    ExecuteMacroTile(
                        aPack,
                        bPack,
                        weightGradient,
                        m0,
                        mLen,
                        n0,
                        nLen,
                        inputWidth,
                        kLen,
                        mr,
                        nr,
                        firstOverwrite,
                        useWide
                    );
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ExecuteMacroTile(
        ReadOnlySpan<float> aPack,
        ReadOnlySpan<float> bPack,
        Span<float> destination,
        int m0,
        int mLen,
        int n0,
        int nLen,
        int cStride,
        int kLen,
        int mr,
        int nr,
        bool overwrite,
        bool useWide
    )
    {
        int aPanelStride = kLen * mr;
        int bPanelStride = kLen * nr;
        int nPanels = (nLen + nr - 1) / nr;
        int mPanels = (mLen + mr - 1) / mr;
        for (int np = 0; np < nPanels; np++)
        {
            int colOffset = n0 + (np * nr);
            int nCols = Math.Min(nr, nLen - (np * nr));
            ReadOnlySpan<float> bPanel = bPack.Slice(np * bPanelStride, bPanelStride);
            for (int mp = 0; mp < mPanels; mp++)
            {
                int rowOffset = m0 + (mp * mr);
                int mRows = Math.Min(mr, mLen - (mp * mr));
                ReadOnlySpan<float> aPanel = aPack.Slice(mp * aPanelStride, aPanelStride);
                if (useWide)
                {
                    DispatchWideMicroKernel(
                        aPanel,
                        bPanel,
                        destination,
                        mRows,
                        nCols,
                        rowOffset,
                        colOffset,
                        cStride,
                        kLen,
                        overwrite
                    );
                }
                else
                {
                    SimdGemmPortableMicroKernels.AccumulatePortableTile(
                        aPanel,
                        bPanel,
                        destination,
                        mRows,
                        nCols,
                        rowOffset,
                        colOffset,
                        cStride,
                        kLen,
                        overwrite
                    );
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void DispatchWideMicroKernel(
        ReadOnlySpan<float> aPanel,
        ReadOnlySpan<float> bPanel,
        Span<float> destination,
        int mRows,
        int nCols,
        int rowOffset,
        int colOffset,
        int cStride,
        int kLen,
        bool overwrite
    )
    {
        if (mRows == SimdGemmTileSizes.WideMr && nCols == SimdGemmTileSizes.WideNr)
        {
            SimdGemmMicroKernels.AccumulateWide8x32(
                aPanel,
                bPanel,
                destination,
                rowOffset,
                colOffset,
                cStride,
                kLen,
                overwrite
            );
        }
        else
        {
            SimdGemmMicroKernels.AccumulateWideEdge(
                aPanel,
                bPanel,
                destination,
                mRows,
                nCols,
                rowOffset,
                colOffset,
                cStride,
                kLen,
                overwrite
            );
        }
    }

    private static void ValidateEntryArguments(
        int inputLength,
        int batchSize,
        int inputWidth,
        int resultGradientLength,
        int outputWidth,
        int weightGradientLength,
        int biasGradientLength,
        int maximumDegree
    )
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(batchSize, SimdGemmTileSizes.BlockedBatchThreshold);
        ArgumentOutOfRangeException.ThrowIfLessThan(inputWidth, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(outputWidth, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(maximumDegree);
        if (
            inputLength < checked((long)batchSize * inputWidth)
            || resultGradientLength < checked((long)batchSize * outputWidth)
            || weightGradientLength < checked((long)outputWidth * inputWidth)
        )
        {
            throw new ArgumentException("Blocked weight-gradient buffer length is smaller than required extents.");
        }

        if (biasGradientLength > 0 && biasGradientLength < outputWidth)
        {
            throw new ArgumentException("Blocked bias-gradient buffer length is smaller than outputWidth.");
        }
    }
}
