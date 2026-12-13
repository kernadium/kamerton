using System;
using System.Numerics;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;
using static Kamerton.Optimized.Tests.Kernels.Simd.BlockedWeightGradientReference;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>
/// Exact bitwise controls for cache-blocked FP32 FMA weight-gradient accumulation (wide and portable),
/// direct small-batch FMA bypass, FP32 FMA-vs-split discrimination, and worker-count invariance.
/// </summary>
public sealed class BlockedWeightGradientFmaTests
{
    /// <summary>Verifies blocked and direct weight gradients match exact ascending-batch scalar sums.</summary>
    /// <param name="batchSize">Batch count spanning direct (&lt;8), single-Kc, exact-Kc, and multi-Kc paths.</param>
    /// <param name="outputWidth">Output features spanning single-row, partial-Mr, exact-Mr, and multi-Mc spans.</param>
    /// <param name="inputWidth">Input features spanning scalar tail, 16-lane, 32-lane, and multi-Nc spans.</param>
    /// <param name="useBFloat16">Whether operands are stored in BFloat16.</param>
    /// <param name="overwrite">Whether destination starts NaN-poisoned or accumulates onto prior sums.</param>
    /// <param name="maximumDegree">Worker cap (1 exercises full 8x32 and wide bias on small outputWidth).</param>
    [Theory]
    [InlineData(1, 5, 19, false, true, 4, Label = "direct-b1-fp32-overwrite")]
    [InlineData(7, 11, 35, true, false, 4, Label = "direct-b7-bf16-accumulate")]
    [InlineData(8, 1, 37, true, true, 4, Label = "direct-o1-b8-bf16-overwrite")]
    [InlineData(8, 8, 32, false, true, 1, Label = "blocked-exact-8x32-fp32-overwrite-deg1")]
    [InlineData(8, 8, 32, false, true, 4, Label = "blocked-exact-8x32-fp32-overwrite-deg4")]
    [InlineData(17, 19, 49, true, false, 1, Label = "blocked-edges-bf16-accumulate-deg1")]
    [InlineData(17, 19, 49, true, false, 4, Label = "blocked-edges-bf16-accumulate-deg4")]
    [InlineData(257, 25, 67, true, true, 1, Label = "blocked-multi-kc-bf16-overwrite-deg1")]
    [InlineData(257, 25, 67, true, true, 4, Label = "blocked-multi-kc-bf16-overwrite-deg4")]
    [InlineData(260, 131, 259, false, false, 4, Label = "blocked-multi-mc-nc-kc-fp32-accumulate")]
    public void ShouldMatchExactAscendingFmaScalarReferenceWhenWeightGradientRuns(
        int batchSize,
        int outputWidth,
        int inputWidth,
        bool useBFloat16,
        bool overwrite,
        int maximumDegree
    )
    {
        // Given: Patterned FP32 or BF16 operands exercising direct, exact-tile, remainder, and multi-panel paths.
        bool expectedBlocked = batchSize >= SimdGemmTileSizes.BlockedBatchThreshold && outputWidth >= 2;
        Assert.Equal(expectedBlocked, SimdGemmBlockedExecution.ShouldUseBlockedWeightGradient(batchSize, outputWidth));

        // When: Production AccumulateDenseGradientRows runs alongside exact ascending scalar reference.
        (uint[] expectedWeight, uint[] actualWeight, uint[] expectedBias, uint[] actualBias) = useBFloat16
            ? RunComparison<BFloat16>(batchSize, outputWidth, inputWidth, overwrite, maximumDegree)
            : RunComparison<float>(batchSize, outputWidth, inputWidth, overwrite, maximumDegree);

        // Then: Every weight-gradient and bias-gradient IEEE-754 bit matches exact ascending order with zero tolerance.
        Assert.Equal(expectedWeight, actualWeight);
        Assert.Equal(expectedBias, actualBias);
    }

    /// <summary>Verifies blocked FP32 FMA gradients are bit-identical across 1, 2, 4, and 16 workers.</summary>
    /// <param name="degree">Explicit worker count cap.</param>
    [Theory]
    [InlineData(1, Label = "serial-1-worker")]
    [InlineData(2, Label = "parallel-2-workers")]
    [InlineData(4, Label = "parallel-4-workers")]
    [InlineData(16, Label = "parallel-16-workers")]
    public void ShouldKeepExactBitsAcrossWorkerCountsWhenBlockedWeightGradientRuns(int degree)
    {
        // Given: Cancellation-sensitive multi-Kc BF16 gradients spanning multiple 8x32 tiles and edge tails.
        const int BatchSize = 263;
        const int OutputWidth = 37;
        const int InputWidth = 71;
        BFloat16[] input = CreateStorage<BFloat16>(BatchSize * InputWidth, seed: 3);
        BFloat16[] grad = CreateCancellationStorage<BFloat16>(BatchSize, OutputWidth);
        float[] expectedWeight = CreateFloats(OutputWidth * InputWidth, seed: 9);
        float[] expectedBias = CreateFloats(OutputWidth, seed: 13);
        float[] actualWeight = (float[])expectedWeight.Clone();
        float[] actualBias = (float[])expectedBias.Clone();
        ReferenceAscendingFma(input, grad, BatchSize, OutputWidth, InputWidth, expectedWeight, expectedBias, false);

        // When: Blocked accumulation executes at the requested worker count with a reusable workspace.
        SimdGemmWorkspace workspace = new();
        SimdProjectionExecution.AccumulateDenseGradientRows<BFloat16>(
            input,
            BatchSize,
            InputWidth,
            grad,
            OutputWidth,
            actualWeight,
            actualBias,
            maximumDegree: degree,
            overwrite: false,
            workspace: workspace
        );

        // Then: Output bits are strictly invariant to worker count and match scalar ascending FMA.
        Assert.Equal(ToBits(expectedWeight), ToBits(actualWeight));
        Assert.Equal(ToBits(expectedBias), ToBits(actualBias));
    }

    /// <summary>Verifies forced wide (8x32) and portable Vector&lt;float&gt; blocked paths match exact FMA.</summary>
    /// <param name="outputWidth">Output features covering full micro-panels and row remainder.</param>
    /// <param name="inputWidth">Input features covering full micro-panels, strip, and scalar tail.</param>
    /// <param name="overwrite">Whether destination is NaN-poisoned overwrite or accumulates.</param>
    /// <param name="useWide">True to force wide 8x32 kernels (even on non-AVX-512 hosts); false for portable.</param>
    [Theory]
    [InlineData(8, 32, true, false, Label = "portable-exact-overwrite")]
    [InlineData(11, 37, false, false, Label = "portable-edges-accumulate")]
    [InlineData(9, 19, true, false, Label = "portable-narrow-overwrite")]
    [InlineData(11, 51, true, true, Label = "forced-wide-8x32-and-edges-overwrite")]
    public void ShouldMatchExactAscendingFmaReferenceWhenExplicitWidthPathRuns(
        int outputWidth,
        int inputWidth,
        bool overwrite,
        bool useWide
    )
    {
        // Given: Multi-batch BF16 inputs and gradients targeting either forced-wide or forced-portable kernels.
        const int BatchSize = 21;
        BFloat16[] input = CreateStorage<BFloat16>(BatchSize * inputWidth, seed: 5);
        BFloat16[] grad = CreateStorage<BFloat16>(BatchSize * outputWidth, seed: 11);
        float[] expectedWeight = overwrite
            ? new float[outputWidth * inputWidth]
            : CreateFloats(outputWidth * inputWidth, 1);
        float[] expectedBias = overwrite ? new float[outputWidth] : CreateFloats(outputWidth, 2);
        float[] actualWeight = (float[])expectedWeight.Clone();
        float[] actualBias = (float[])expectedBias.Clone();
        if (overwrite)
        {
            Array.Fill(actualWeight, float.NaN);
            Array.Fill(actualBias, float.NaN);
        }

        ReferenceAscendingFma(input, grad, BatchSize, outputWidth, inputWidth, expectedWeight, expectedBias, overwrite);

        // When: Explicit width blocked FMA executes at maximumDegree=1 so full Mr x Nr tiles always run.
        SimdGemmBlockedExecution.AccumulateWeightGradientsWithWidth<BFloat16>(
            input,
            BatchSize,
            inputWidth,
            grad,
            outputWidth,
            actualWeight,
            actualBias,
            maximumDegree: 1,
            overwrite: overwrite,
            useWide: useWide
        );

        // Then: Output matches exact ascending MathF.FusedMultiplyAdd bit-for-bit.
        Assert.Equal(ToBits(expectedWeight), ToBits(actualWeight));
        Assert.Equal(ToBits(expectedBias), ToBits(actualBias));
    }

    /// <summary>Distinguishes fused FMA (-2^-46) from split multiply-add (+0) across all paths.</summary>
    /// <param name="batchSize">Batch size selecting direct (&lt;8), streaming FMA, or blocked FMA paths.</param>
    /// <param name="outputWidth">Output rows spanning single-row, full micro-panel, and remainder rows.</param>
    /// <param name="activeBatch">Single batch row carrying (1+2^-23)*(1-2^-23); all other rows are zero.</param>
    /// <param name="dispatchMode">0 = production dispatch, 1 = forced wide (useWide:true), 2 = forced portable.</param>
    /// <param name="expectFused">True for exact -2^-46 (FMA); false for exact +0 (split multiply-add).</param>
    [Theory]
    [InlineData(5, 3, 1, 0, false, Label = "direct-b5-quad-split")]
    [InlineData(5, 3, 4, 0, false, Label = "direct-b5-tail-split")]
    [InlineData(9, 1, 1, 0, true, Label = "direct-o1-b9-quad-fma")]
    [InlineData(9, 1, 8, 0, true, Label = "direct-o1-b9-tail-fma")]
    [InlineData(8, 11, 3, 0, true, Label = "blocked-production-b8-fma")]
    [InlineData(8, 11, 3, 1, true, Label = "blocked-forced-wide-b8-fma")]
    [InlineData(8, 7, 3, 2, true, Label = "blocked-forced-portable-b8-fma")]
    public void ShouldDistinguishFusedMultiplyAddFromSplitWhenDiscriminatorRuns(
        int batchSize,
        int outputWidth,
        int activeBatch,
        int dispatchMode,
        bool expectFused
    )
    {
        // Given: Accumulator -1 with one active row (1+2^-23)*(1-2^-23) and zero products on every other row.
        int inputWidth = dispatchMode == 2 ? (Vector<float>.Count * 3) + 3 : 51;
        float inputFactor = BitConverter.UInt32BitsToSingle(0x3F800001U);
        float gradFactor = BitConverter.UInt32BitsToSingle(0x3F7FFFFEU);
        uint expectedBits = expectFused ? 0xA8800000U : 0x00000000U;
        Assert.Equal(
            0xA8800000U,
            BitConverter.SingleToUInt32Bits(MathF.FusedMultiplyAdd(inputFactor, gradFactor, -1.0F))
        );
        Assert.Equal(0x00000000U, BitConverter.SingleToUInt32Bits(-1.0F + (inputFactor * gradFactor)));
        float[] input = new float[batchSize * inputWidth];
        float[] grad = new float[batchSize * outputWidth];
        Array.Fill(input, inputFactor, activeBatch * inputWidth, inputWidth);
        Array.Fill(grad, gradFactor, activeBatch * outputWidth, outputWidth);
        float[] weight = new float[outputWidth * inputWidth];
        Array.Fill(weight, -1.0F);

        // When: The direct, production blocked, forced-wide, or forced-portable kernel accumulates at degree=1.
        if (dispatchMode == 0)
        {
            SimdProjectionExecution.AccumulateProjectionGradientRows<float>(
                input,
                batchSize,
                inputWidth,
                grad,
                outputWidth,
                weight,
                maximumDegree: 1,
                overwrite: false
            );
        }
        else
        {
            SimdGemmBlockedExecution.AccumulateWeightGradientsWithWidth<float>(
                input,
                batchSize,
                inputWidth,
                grad,
                outputWidth,
                weight,
                default,
                maximumDegree: 1,
                overwrite: false,
                useWide: dispatchMode == 1
            );
        }

        // Then: Every cell matches exact IEEE-754 bits (-2^-46 for FMA paths, +0.0f for batch < 8 split path).
        Assert.All(weight, cell => Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(cell)));
    }
}
