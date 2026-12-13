using System;
using System.Numerics;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;
using static Kamerton.Optimized.Tests.Kernels.Simd.BlockedRowGemmReference;
using static Kamerton.Optimized.Tests.Kernels.Simd.BlockedWeightGradientReference;

namespace Kamerton.Optimized.Tests.Kernels.Simd;

/// <summary>
/// Exact bitwise controls for cache-blocked FP32 FMA input-gradient (dX / MatMul) and forward
/// projections across wide, portable, prepared, span, multi-worker, and FMA-vs-split discriminator paths.
/// </summary>
public sealed class BlockedRowGemmFmaTests
{
    /// <summary>Verifies blocked and direct MatMul / dX match exact ascending scalar order bit-for-bit.</summary>
    /// <param name="leftRows">Row count spanning direct (&lt;8), exact-8, remainder, and multi-Mc extents.</param>
    /// <param name="sharedDim">Shared K dimension spanning 1, partial-8, exact-Kc, and multi-Kc extents.</param>
    /// <param name="rightCols">Output N width spanning 1, exact-32, remainder, and multi-Nc extents.</param>
    /// <param name="useBFloat16">Whether operands and outputs use BFloat16 storage.</param>
    /// <param name="degree">Worker cap (1 exercises full 8x32 tiles on 8-row shapes).</param>
    [Theory]
    [InlineData(5, 19, 35, false, 4, Label = "dx-direct-r5-fp32")]
    [InlineData(7, 17, 37, true, 4, Label = "dx-direct-r7-bf16")]
    [InlineData(8, 1, 35, true, 1, Label = "dx-blocked-k1-bf16-deg1")]
    [InlineData(8, 19, 32, false, 1, Label = "dx-blocked-exact-8x32-fp32-deg1")]
    [InlineData(8, 19, 32, false, 4, Label = "dx-blocked-exact-8x32-fp32-deg4")]
    [InlineData(17, 257, 49, true, 1, Label = "dx-blocked-multi-kc-bf16-deg1")]
    [InlineData(17, 257, 49, true, 4, Label = "dx-blocked-multi-kc-bf16-deg4")]
    [InlineData(131, 260, 259, false, 4, Label = "dx-blocked-multi-mc-nc-kc-fp32")]
    public void ShouldMatchExactAscendingReferenceWhenMatrixMultiplyRuns(
        int leftRows,
        int sharedDim,
        int rightCols,
        bool useBFloat16,
        int degree
    )
    {
        // Given: Patterned operands covering direct (<8) and blocked (>=8) input-gradient / MatMul extents.
        bool expectedBlocked = leftRows >= SimdGemmTileSizes.BlockedBatchThreshold;
        Assert.Equal(
            expectedBlocked,
            SimdGemmRowBlockedExecution.ShouldUseBlockedMatrixMultiply(leftRows, sharedDim, rightCols)
        );

        // When: MultiplyRows and span Multiply run into NaN-poisoned outputs alongside exact scalar reference.
        (byte[] expected, byte[] rowsActual, byte[] spanActual) = useBFloat16
            ? RunMatrixCase<BFloat16>(leftRows, sharedDim, rightCols, degree, expectedBlocked)
            : RunMatrixCase<float>(leftRows, sharedDim, rightCols, degree, expectedBlocked);

        // Then: Every output bit matches exact ascending order with zero tolerance.
        Assert.Equal(expected, rowsActual);
        Assert.Equal(expected, spanActual);
    }

    /// <summary>Verifies blocked and direct forward projections match exact ascending order bit-for-bit.</summary>
    /// <param name="batchSize">Batch count spanning direct (&lt;8), exact-8, remainder, and multi-Mc extents.</param>
    /// <param name="inputWidth">Input width K spanning 1, partial-8, exact-Kc, and multi-Kc extents.</param>
    /// <param name="outputWidth">Output width N spanning scalar head (1), exact-32, remainder, and multi-Nc.</param>
    /// <param name="useBFloat16">Whether operands and outputs use BFloat16 storage.</param>
    /// <param name="includeBias">Whether affine bias is added after FP32 reduction.</param>
    /// <param name="degree">Worker cap (1 exercises full 8x32 tiles on 8-row shapes).</param>
    [Theory]
    [InlineData(5, 19, 35, false, true, 4, Label = "fwd-direct-b5-fp32-biased")]
    [InlineData(7, 17, 37, true, false, 4, Label = "fwd-direct-b7-bf16-unbiased")]
    [InlineData(8, 35, 1, true, true, 1, Label = "fwd-blocked-o1-bf16-biased-deg1")]
    [InlineData(8, 19, 32, false, true, 1, Label = "fwd-blocked-exact-8x32-fp32-biased-deg1")]
    [InlineData(8, 19, 32, false, false, 4, Label = "fwd-blocked-exact-8x32-fp32-unbiased-deg4")]
    [InlineData(17, 257, 49, true, true, 1, Label = "fwd-blocked-multi-kc-bf16-biased-deg1")]
    [InlineData(17, 257, 49, true, true, 4, Label = "fwd-blocked-multi-kc-bf16-biased-deg4")]
    [InlineData(131, 260, 259, false, true, 4, Label = "fwd-blocked-multi-mc-nc-kc-fp32-biased")]
    public void ShouldMatchExactAscendingReferenceWhenForwardProjectionRuns(
        int batchSize,
        int inputWidth,
        int outputWidth,
        bool useBFloat16,
        bool includeBias,
        int degree
    )
    {
        // Given: Patterned forward operands covering direct (<8) and blocked (>=8) biased/unbiased extents.
        bool expectedBlocked = batchSize >= SimdGemmTileSizes.BlockedBatchThreshold;
        Assert.Equal(
            expectedBlocked,
            SimdGemmRowBlockedExecution.ShouldUseBlockedForward(batchSize, inputWidth, outputWidth)
        );

        // When: Unprepared, prepared, and span forward projections run into NaN-poisoned outputs.
        (byte[] expected, byte[] rowsActual, byte[] prepActual, byte[] spanActual) = useBFloat16
            ? RunForwardCase<BFloat16>(batchSize, inputWidth, outputWidth, includeBias, degree, expectedBlocked)
            : RunForwardCase<float>(batchSize, inputWidth, outputWidth, includeBias, degree, expectedBlocked);

        // Then: Unprepared, prepared, and span paths match exact ascending reference bit-for-bit.
        Assert.Equal(expected, rowsActual);
        Assert.Equal(expected, prepActual);
        Assert.Equal(expected, spanActual);
    }

    /// <summary>Verifies blocked dX and Forward are bit-identical across 1, 2, 4, and 16 workers.</summary>
    /// <param name="degree">Explicit worker cap.</param>
    [Theory]
    [InlineData(1, Label = "row-gemm-1-worker")]
    [InlineData(2, Label = "row-gemm-2-workers")]
    [InlineData(4, Label = "row-gemm-4-workers")]
    [InlineData(16, Label = "row-gemm-16-workers")]
    public void ShouldKeepExactBitsAcrossWorkerCountsWhenRowBlockedGemmRuns(int degree)
    {
        // Given: Cancellation-sensitive multi-Kc BF16 tensors spanning multiple 8x32 tiles and edge tails.
        const int Rows = 37;
        const int Shared = 263;
        const int Cols = 71;
        BFloat16[] left = CreateCancellationStorage<BFloat16>(Rows, Shared);
        BFloat16[] rightDx = CreateStorage<BFloat16>(Shared * Cols, seed: 3);
        BFloat16[] weightFwd = CreateStorage<BFloat16>(Cols * Shared, seed: 5);
        BFloat16[] biasFwd = CreateStorage<BFloat16>(Cols, seed: 9);
        byte[] expectedDx = ReferenceMatrixMultiply<BFloat16>(left, Rows, Shared, rightDx, Cols, useFma: true);
        byte[] expectedFwd = ReferenceForward<BFloat16>(left, Rows, Shared, weightFwd, Cols, biasFwd, useFma: true);
        BFloat16[] actualDx = CreateNaNStorage<BFloat16>(Rows * Cols);
        BFloat16[] actualFwd = CreateNaNStorage<BFloat16>(Rows * Cols);

        // When: Both dX and Forward execute at the requested worker count sharing one workspace.
        SimdGemmWorkspace workspace = new();
        SimdMatrixExecution.MultiplyRows<BFloat16>(left, Rows, Shared, rightDx, Cols, actualDx, degree, workspace);
        SimdProjectionExecution.ProjectRowsWithBias<BFloat16>(
            left,
            Rows,
            Shared,
            weightFwd,
            Cols,
            biasFwd,
            actualFwd,
            degree,
            workspace: workspace
        );

        // Then: Output bits are strictly invariant across worker counts and match scalar ascending FMA.
        Assert.Equal(expectedDx, ToRawBytes<BFloat16>(actualDx));
        Assert.Equal(expectedFwd, ToRawBytes<BFloat16>(actualFwd));
    }

    /// <summary>Verifies forced wide and portable blocked dX and Forward paths match exact FMA.</summary>
    /// <param name="isForward">True for Forward (with bias); false for MatMul / dX.</param>
    /// <param name="useBFloat16">Whether operands and outputs use BFloat16 storage.</param>
    /// <param name="useWide">True for forced wide 8x32 kernels; false for forced portable kernels.</param>
    [Theory]
    [InlineData(false, false, false, Label = "dx-forced-portable-fp32")]
    [InlineData(false, true, false, Label = "dx-forced-portable-bf16")]
    [InlineData(false, true, true, Label = "dx-forced-wide-bf16")]
    [InlineData(true, false, false, Label = "fwd-forced-portable-fp32-biased")]
    [InlineData(true, true, false, Label = "fwd-forced-portable-bf16-biased")]
    [InlineData(true, true, true, Label = "fwd-forced-wide-bf16-biased")]
    public void ShouldMatchExactAscendingFmaWhenExplicitWidthRowGemmRuns(bool isForward, bool useBFloat16, bool useWide)
    {
        // Given: Multi-tile dimensions hitting full Mr x Nr tiles, vector strips, and scalar tails at degree=1.
        const int Rows = 11;
        const int Shared = 259;
        int cols = useWide ? 51 : (Vector<float>.Count * 3) + 3;

        // When: Explicit-width blocked dX or Forward runs into a NaN-poisoned output buffer.
        (byte[] expected, byte[] actual) = useBFloat16
            ? RunExplicitWidthCase<BFloat16>(isForward, Rows, Shared, cols, useWide)
            : RunExplicitWidthCase<float>(isForward, Rows, Shared, cols, useWide);

        // Then: Wide and portable blocked outputs match exact ascending MathF.FusedMultiplyAdd bit-for-bit.
        Assert.Equal(expected, actual);
    }

    /// <summary>Distinguishes fused FMA (-2^-46) from split multiply-add (+0) across dX and Forward paths.</summary>
    /// <param name="isForward">True for Forward; false for MatMul / dX.</param>
    /// <param name="rows">Row / batch count (&lt;8 for direct split; &gt;=8 for blocked FMA).</param>
    /// <param name="dispatchMode">0=production, 1=forced wide, 2=forced portable, 3=prepared/span.</param>
    /// <param name="expectFused">True for exact -2^-46 (0xA8800000); false for exact +0 (0x00000000).</param>
    [Theory]
    [InlineData(false, 5, 0, false, Label = "dx-direct-r5-split")]
    [InlineData(false, 5, 3, false, Label = "dx-span-r5-split")]
    [InlineData(false, 11, 0, true, Label = "dx-blocked-prod-r11-fma")]
    [InlineData(false, 11, 1, true, Label = "dx-blocked-wide-r11-fma")]
    [InlineData(false, 11, 2, true, Label = "dx-blocked-portable-r11-fma")]
    [InlineData(false, 11, 3, true, Label = "dx-span-r11-fma")]
    [InlineData(true, 5, 0, false, Label = "fwd-direct-b5-split")]
    [InlineData(true, 5, 3, false, Label = "fwd-prepared-b5-split")]
    [InlineData(true, 11, 0, true, Label = "fwd-blocked-prod-b11-fma")]
    [InlineData(true, 11, 1, true, Label = "fwd-blocked-wide-b11-fma")]
    [InlineData(true, 11, 2, true, Label = "fwd-blocked-portable-b11-fma")]
    [InlineData(true, 11, 3, true, Label = "fwd-prepared-b11-fma")]
    public void ShouldDistinguishFusedMultiplyAddFromSplitWhenRowGemmDiscriminatorRuns(
        bool isForward,
        int rows,
        int dispatchMode,
        bool expectFused
    )
    {
        // Given: Depth 0 seeds -1.0f, depth 1 contributes (1+2^-23)*(1-2^-23), and depths 2..15 are zero.
        const int Shared = 16;
        int cols = dispatchMode == 2 ? (Vector<float>.Count * 3) + 3 : 51;
        float inputFactor = BitConverter.UInt32BitsToSingle(0x3F800001U);
        float weightFactor = BitConverter.UInt32BitsToSingle(0x3F7FFFFEU);
        uint expectedBits = expectFused ? 0xA8800000U : 0x00000000U;
        Assert.Equal(
            0xA8800000U,
            BitConverter.SingleToUInt32Bits(MathF.FusedMultiplyAdd(inputFactor, weightFactor, -1.0F))
        );
        Assert.Equal(0x00000000U, BitConverter.SingleToUInt32Bits(-1.0F + (inputFactor * weightFactor)));

        float[] left = new float[rows * Shared];
        float[] right = new float[isForward ? cols * Shared : Shared * cols];
        PopulateDiscriminatorOperands(left, right, rows, Shared, cols, isForward, inputFactor, weightFactor);
        float[] actual = CreateNaNStorage<float>(rows * cols);

        // When: The selected direct, blocked, forced-wide, forced-portable, span, or prepared path runs.
        DispatchDiscriminator(left, right, actual, rows, Shared, cols, isForward, dispatchMode);

        // Then: Every cell matches exact IEEE-754 bits (-2^-46 for >=8 FMA, +0.0f for <8 split).
        Assert.All(actual, cell => Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(cell)));
    }
}
