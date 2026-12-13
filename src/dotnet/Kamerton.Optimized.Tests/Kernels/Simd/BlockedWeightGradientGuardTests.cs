using System;
using System.Numerics;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;
using static Kamerton.Optimized.Tests.Kernels.Simd.BlockedWeightGradientReference;

namespace Kamerton.Optimized.Tests.Kernels.Simd;

/// <summary>
/// Workspace reuse, tile-constant divisibility, and fail-closed bounds guard tests for blocked FP32 FMA GEMM.
/// </summary>
public sealed class BlockedWeightGradientGuardTests
{
    /// <summary>
    /// Verifies SimdGemmWorkspace reuses buffers across distinct calls and owner counts, rents when busy,
    /// and leaks zero stale padding from a large multi-panel call into a smaller subsequent call.
    /// </summary>
    [Fact]
    public void ShouldReuseWorkspaceAcrossCallsRentWhenBusyAndIsolateSmallerCalls()
    {
        // Given: Small (12x10x35) and large (260x131x259) fixtures sharing one workspace with separate outputs.
        SimdGemmWorkspace workspace = new();
        float[] smallInput = CreateFloats(12 * 35, seed: 4);
        float[] smallGrad = CreateFloats(12 * 10, seed: 8);
        float[] expectedSmallW = new float[10 * 35];
        float[] expectedSmallB = new float[10];
        ReferenceAscendingFma(smallInput, smallGrad, 12, 10, 35, expectedSmallW, expectedSmallB, overwrite: true);

        float[] largeInput = CreateFloats(260 * 259, seed: 2);
        float[] largeGrad = CreateFloats(260 * 131, seed: 6);
        float[] expectedLargeW = new float[131 * 259];
        float[] expectedLargeB = new float[131];
        ReferenceAscendingFma(largeInput, largeGrad, 260, 131, 259, expectedLargeW, expectedLargeB, overwrite: true);

        float[] firstW = CreateNaNBuffer(10 * 35);
        float[] firstB = CreateNaNBuffer(10);
        float[] reenteredW = CreateNaNBuffer(10 * 35);
        float[] reenteredB = CreateNaNBuffer(10);
        float[] largeW = CreateNaNBuffer(131 * 259);
        float[] largeB = CreateNaNBuffer(131);
        float[] afterLargeW = CreateNaNBuffer(10 * 35);
        float[] afterLargeB = CreateNaNBuffer(10);

        // When: Warm workspace, re-enter under active lease, then after release run large (deg=4) and small (deg=2).
        RunOverwrite(smallInput, 12, 35, smallGrad, 10, firstW, firstB, degree: 2, workspace);
        using (SimdGemmBufferLease held = SimdGemmWorkspace.Acquire(workspace, 2))
        {
            Assert.Equal(2, held.Workers.Length);
            RunOverwrite(smallInput, 12, 35, smallGrad, 10, reenteredW, reenteredB, degree: 2, workspace);
        }

        RunOverwrite(largeInput, 260, 259, largeGrad, 131, largeW, largeB, degree: 4, workspace);
        RunOverwrite(smallInput, 12, 35, smallGrad, 10, afterLargeW, afterLargeB, degree: 2, workspace);

        // Then: Every independent call matches exact ascending FMA bits with zero cross-call padding leakage.
        Assert.Equal(ToBits(expectedSmallW), ToBits(firstW));
        Assert.Equal(ToBits(expectedSmallB), ToBits(firstB));
        Assert.Equal(ToBits(expectedSmallW), ToBits(reenteredW));
        Assert.Equal(ToBits(expectedSmallB), ToBits(reenteredB));
        Assert.Equal(ToBits(expectedLargeW), ToBits(largeW));
        Assert.Equal(ToBits(expectedLargeB), ToBits(largeB));
        Assert.Equal(ToBits(expectedSmallW), ToBits(afterLargeW));
        Assert.Equal(ToBits(expectedSmallB), ToBits(afterLargeB));
    }

    /// <summary>Verifies macro-tile extents Mc and Nc are exact multiples of fixed register-tile blocks.</summary>
    [Fact]
    public void ShouldKeepMacroTileSizesMultiplesOfRegisterBlocksWhenConstantsChecked()
    {
        // Given: Named cache-blocking macro-tile and fixed micro-kernel register-tile constants.
        int mc = SimdGemmTileSizes.Mc;
        int nc = SimdGemmTileSizes.Nc;

        // When: Checking divisibility against wide AVX-512 and portable Vector<float> register blocks.
        int wideRowRemainder = mc % SimdGemmTileSizes.WideMr;
        int portableRowRemainder = mc % SimdGemmTileSizes.PortableMr;
        int wideColRemainder = nc % SimdGemmTileSizes.WideNr;
        int vectorColRemainder = nc % Vector<float>.Count;
        int portableColRemainder = nc % SimdGemmTileSizes.PortableNr;

        // Then: All macro-tile extents divide cleanly by the micro-kernel row and column blocks.
        Assert.Equal(0, wideRowRemainder);
        Assert.Equal(0, portableRowRemainder);
        Assert.Equal(0, wideColRemainder);
        Assert.Equal(0, vectorColRemainder);
        Assert.Equal(0, portableColRemainder);
    }

    /// <summary>Verifies packing and bias guards fail closed on short source or destination spans.</summary>
    [Fact]
    public void ShouldRejectUndersizedBuffersWhenPackingOrBiasGuardsRun()
    {
        // Given: Short buffers paired with valid counterparts targeting every packing and bias helper.
        float[] small = new float[4];
        float[] validBias = new float[8];

        // When: Packing and bias helpers validate out-of-bounds source, destination, or panel dimensions.
        Action[] invalidCalls =
        [
            () => SimdGemmPacking.PackBatchMajorPanels<float>(small, 4, 0, 2, 0, 4, 8, new float[16]),
            () => SimdGemmPacking.PackBatchMajorPanels<float>(new float[16], 4, 0, 2, 0, 4, 8, small),
            () => SimdGemmPacking.PackBatchMajorPanels<float>(new float[64], 32, 0, 2, 0, 32, 32, new float[8]),
            () => SimdGemmPacking.PackBatchMajorPanels<float>(new float[16], 4, 0, 2, 0, 4, 0, new float[16]),
            () => SimdGemmScalarPacking.PackScalar<float>(small, 4, 0, 2, 0, 4, 4, new float[16]),
            () => SimdGemmScalarPacking.PackScalar<float>(new float[64], 32, 0, 2, 0, 32, 32, new float[8]),
            () => SimdGemmPacking.AccumulateBiasFromPackedA(new float[16], 8, 2, 8, small, overwrite: true),
            () => SimdGemmPacking.AccumulateBiasFromPackedA(new float[15], 8, 2, 8, validBias, overwrite: true),
            () => SimdGemmPacking.AccumulateBiasFromPackedA(new float[4], 4, 4, 4, new float[4], overwrite: true),
            () => SimdGemmPacking.AccumulateBiasFromPackedA(new float[16], 8, 2, 0, validBias, overwrite: true),
            () => SimdGemmScalarPacking.AccumulateBiasTail(new float[4], 0, 4, 4, 4, new float[4], overwrite: true),
            () => SimdGemmScalarPacking.AccumulateBiasTail(new float[16], 0, 4, 4, 4, new float[3], overwrite: true),
            () => SimdGemmScalarPacking.AccumulateBiasTail(new float[16], 5, 4, 4, 4, new float[4], overwrite: true),
        ];

        // Then: Every packing and bias guard throws ArgumentException before unsafe memory access.
        foreach (Action call in invalidCalls)
        {
            Assert.Throws<ArgumentException>(call);
        }

        ArgumentException shortPackedBias = Assert.Throws<ArgumentException>(() =>
            SimdGemmPacking.AccumulateBiasFromPackedA(new float[15], 8, 2, 8, validBias, overwrite: true)
        );
        Assert.Equal("aPack", shortPackedBias.ParamName);
    }

    /// <summary>Verifies wide, portable, and scalar-block micro-kernel guards fail closed on bad spans.</summary>
    [Fact]
    public void ShouldRejectUndersizedBuffersWhenMicroKernelGuardsRun()
    {
        // Given: Short buffers targeting wide 8x32, wide edge, portable tile, and shared scalar block guards.
        float[] small = new float[4];
        float[] validWeight = new float[64];
        int pNr = SimdGemmTileSizes.PortableNr;

        // When: Each micro-kernel helper receives an undersized panel, destination, or invalid column range.
        Action[] invalidCalls =
        [
            () => SimdGemmMicroKernels.AccumulateWide8x32(new float[8], new float[32], small, 0, 0, 32, 1, true),
            () => SimdGemmMicroKernels.AccumulateWide8x32(small, new float[32], new float[256], 0, 0, 32, 1, true),
            () => CallWideEdge(small, 1),
            () => CallWideEdge(new float[8], 0),
            () => CallPortableTile(pNr, small),
            () => CallScalarBlock(new float[8], small, startCol: 0),
            () => CallScalarBlock(new float[2], validWeight, startCol: 0),
            () => CallScalarBlock(new float[8], validWeight, startCol: 4),
        ];

        // Then: Every micro-kernel guard rejects the malformed call with ArgumentException.
        foreach (Action call in invalidCalls)
        {
            Assert.Throws<ArgumentException>(call);
        }
    }

    /// <summary>Verifies AccumulateWeightGradientsWithWidth rejects invalid ranges without mutating dW.</summary>
    /// <param name="batchSize">Batch size under test (including 0 and 7 below BlockedBatchThreshold).</param>
    /// <param name="inputWidth">Input feature count under test.</param>
    /// <param name="outputWidth">Output feature count under test.</param>
    /// <param name="maximumDegree">Worker cap under test.</param>
    [Theory]
    [InlineData(0, 2, 2, 1, Label = "entry-batch-zero")]
    [InlineData(7, 2, 2, 1, Label = "entry-batch-below-threshold")]
    [InlineData(8, 0, 2, 1, Label = "entry-input-width-zero")]
    [InlineData(8, 2, 0, 1, Label = "entry-output-width-zero")]
    [InlineData(8, 2, 2, -1, Label = "entry-degree-negative")]
    public void ShouldRejectOutOfRangeArgumentsWhenBlockedEntryRuns(
        int batchSize,
        int inputWidth,
        int outputWidth,
        int maximumDegree
    )
    {
        // Given: A sentinel weight buffer paired with invalid dimensions and overwrite=true.
        float[] sentinel = [1.5F, -2.5F, 3.5F, -4.5F];
        float[] valid = new float[32];

        // When: AccumulateWeightGradientsWithWidth validates entry arguments.
        void Action() =>
            SimdGemmBlockedExecution.AccumulateWeightGradientsWithWidth<float>(
                valid,
                batchSize,
                inputWidth,
                valid,
                outputWidth,
                sentinel,
                default,
                maximumDegree,
                overwrite: true,
                useWide: false
            );

        // Then: ArgumentOutOfRangeException is thrown and the sentinel buffer remains unmodified.
        Assert.Throws<ArgumentOutOfRangeException>(Action);
        Assert.Equal(ToBits([1.5F, -2.5F, 3.5F, -4.5F]), ToBits(sentinel));
    }

    /// <summary>Verifies AccumulateWeightGradientsWithWidth rejects undersized input, grad, weight, or bias.</summary>
    /// <param name="inputLen">Length of input buffer.</param>
    /// <param name="gradLen">Length of result gradient buffer.</param>
    /// <param name="weightLen">Length of weight gradient buffer.</param>
    /// <param name="biasLen">Length of bias gradient buffer (0 omits bias).</param>
    [Theory]
    [InlineData(4, 32, 16, 0, Label = "entry-short-input")]
    [InlineData(32, 4, 16, 0, Label = "entry-short-grad")]
    [InlineData(32, 32, 4, 0, Label = "entry-short-weight")]
    [InlineData(32, 32, 16, 2, Label = "entry-short-bias")]
    public void ShouldRejectShortBuffersWhenBlockedEntryRuns(int inputLen, int gradLen, int weightLen, int biasLen)
    {
        // Given: Valid 8x4x4 dimensions paired with one undersized operand or destination buffer.
        float[] input = new float[inputLen];
        float[] grad = new float[gradLen];
        float[] weight = new float[weightLen];
        Memory<float> bias = biasLen == 0 ? default : new float[biasLen];

        // When: AccumulateWeightGradientsWithWidth validates required buffer extents.
        void Action() =>
            SimdGemmBlockedExecution.AccumulateWeightGradientsWithWidth<float>(
                input,
                8,
                4,
                grad,
                4,
                weight,
                bias,
                1,
                overwrite: true,
                useWide: false
            );

        // Then: The entry guard fails closed with ArgumentException before allocating or touching memory.
        Assert.Throws<ArgumentException>(Action);
    }

    private static void CallWideEdge(float[] aPanel, int mRows) =>
        SimdGemmMicroKernels.AccumulateWideEdge(aPanel, new float[32], new float[256], mRows, 1, 0, 0, 32, 1, true);

    private static void CallPortableTile(int pNr, float[] dst) =>
        SimdGemmPortableMicroKernels.AccumulatePortableTile(new float[4], new float[pNr], dst, 4, 4, 0, 0, 4, 1, true);

    private static void CallScalarBlock(float[] aPanel, float[] dst, int startCol) =>
        SimdGemmMicroKernelSupport.AccumulateScalarBlock(
            aPanel,
            new float[32],
            dst,
            2,
            startCol,
            4,
            4,
            16,
            0,
            0,
            4,
            1,
            true
        );

    private static void RunOverwrite(
        float[] input,
        int batch,
        int inputWidth,
        float[] grad,
        int outputWidth,
        float[] weight,
        float[] bias,
        int degree,
        SimdGemmWorkspace workspace
    )
    {
        SimdProjectionExecution.AccumulateDenseGradientRows<float>(
            input,
            batch,
            inputWidth,
            grad,
            outputWidth,
            weight,
            bias,
            maximumDegree: degree,
            overwrite: true,
            workspace: workspace
        );
    }

    private static float[] CreateNaNBuffer(int length)
    {
        float[] buffer = new float[length];
        Array.Fill(buffer, float.NaN);
        return buffer;
    }
}
