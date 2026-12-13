using System;
using System.Numerics;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;
using static Kamerton.Optimized.Tests.Kernels.Simd.BlockedRowGemmReference;
using static Kamerton.Optimized.Tests.Kernels.Simd.BlockedWeightGradientReference;

namespace Kamerton.Optimized.Tests.Kernels.Simd;

/// <summary>
/// Workspace reuse, large-then-small isolation, BF16 finite-epilogue checks, and fail-closed bounds guards
/// for transposed packing, row-blocked dX / Forward GEMM, and tile epilogue helpers.
/// </summary>
public sealed class BlockedRowGemmGuardTests
{
    /// <summary>
    /// Verifies one SimdGemmWorkspace serves dX and Forward across distinct outputs, lease re-entry,
    /// owner-count changes, and large-then-small isolation with zero stale padding leakage.
    /// </summary>
    [Fact]
    public void ShouldReuseWorkspaceAndIsolateSmallerCallsWhenRowGemmRuns()
    {
        // Given: Small (12x35x10) and large (131x260x259) fixtures sharing one workspace with NaN outputs.
        SimdGemmWorkspace workspace = new();
        float[] smallIn = CreateFloats(12 * 35, seed: 1);
        float[] smallW = CreateFloats(10 * 35, seed: 3);
        float[] smallBias = CreateFloats(10, seed: 5);
        byte[] expectedFwdSmall = ReferenceForward<float>(smallIn, 12, 35, smallW, 10, smallBias, useFma: true);
        float[] smallDxR = CreateFloats(35 * 10, seed: 7);
        byte[] expectedDxSmall = ReferenceMatrixMultiply<float>(smallIn, 12, 35, smallDxR, 10, useFma: true);

        float[] largeIn = CreateFloats(131 * 260, seed: 2);
        float[] largeW = CreateFloats(259 * 260, seed: 4);
        float[] largeBias = CreateFloats(259, seed: 6);
        byte[] expectedFwdLarge = ReferenceForward<float>(largeIn, 131, 260, largeW, 259, largeBias, useFma: true);

        float[] warmFwd = CreateNaNStorage<float>(12 * 10);
        float[] reenteredFwd = CreateNaNStorage<float>(12 * 10);
        float[] largeFwd = CreateNaNStorage<float>(131 * 259);
        float[] afterLargeFwd = CreateNaNStorage<float>(12 * 10);
        float[] afterLargeDx = CreateNaNStorage<float>(12 * 10);

        // When: Warm, re-enter under held lease, then after release run large (deg=4) followed by small (deg=2).
        RunFwd(smallIn, 12, 35, smallW, 10, smallBias, warmFwd, 2, workspace);
        using (SimdGemmBufferLease held = SimdGemmWorkspace.Acquire(workspace, 2))
        {
            Assert.Equal(2, held.Workers.Length);
            RunFwd(smallIn, 12, 35, smallW, 10, smallBias, reenteredFwd, 2, workspace);
        }

        RunFwd(largeIn, 131, 260, largeW, 259, largeBias, largeFwd, 4, workspace);
        RunFwd(smallIn, 12, 35, smallW, 10, smallBias, afterLargeFwd, 2, workspace);
        SimdMatrixExecution.MultiplyRows<float>(smallIn, 12, 35, smallDxR, 10, afterLargeDx, 2, workspace);

        // Then: Every independent call matches exact ascending FMA bits with zero stale padding leakage.
        Assert.Equal(expectedFwdSmall, ToRawBytes<float>(warmFwd));
        Assert.Equal(expectedFwdSmall, ToRawBytes<float>(reenteredFwd));
        Assert.Equal(expectedFwdLarge, ToRawBytes<float>(largeFwd));
        Assert.Equal(expectedFwdSmall, ToRawBytes<float>(afterLargeFwd));
        Assert.Equal(expectedDxSmall, ToRawBytes<float>(afterLargeDx));
    }

    /// <summary>Verifies transposed packers reject short source, short destination, and invalid extents.</summary>
    [Fact]
    public void ShouldRejectUndersizedBuffersWhenTransposedPackingGuardsRun()
    {
        // Given: Short buffers paired with valid counterparts targeting wide and scalar transposed packers.
        float[] small = new float[4];

        // When: Transposed packing helpers validate malformed source, destination, or panel extents.
        Action[] invalidCalls =
        [
            () => PackTransposed(small, 8, 0, 8, 8, new float[64]),
            () => PackTransposed(new float[64], 8, 0, 8, 8, small),
            () => PackTransposed(new float[256], 8, 0, 32, 32, new float[64]),
            () => PackTransposed(new float[64], 8, 0, 8, 0, new float[64]),
            () => PackScalar(small, 8, 0, 8, 4, new float[64]),
            () => PackScalar(new float[256], 8, 0, 32, 32, new float[64]),
            () => PackScalar(new float[64], 8, -1, 8, 4, new float[64]),
        ];

        // Then: Every transposed packer rejects out-of-bounds spans before accessing memory.
        foreach (Action call in invalidCalls)
        {
            Assert.Throws<ArgumentException>(call);
        }
    }

    /// <summary>Verifies tile epilogue rejects invalid scratch/destination/bias extents and non-finite BF16.</summary>
    [Fact]
    public void ShouldRejectInvalidBuffersAndNonFiniteBf16WhenTileEpilogueRuns()
    {
        // Given: Undersized scratch/destination/bias spans and an overflowing FP32 value targeting BF16 store.
        float[] scratch = new float[32];
        float[] small = new float[4];
        float[] validDst = new float[64];
        float[] overflow = new float[32];
        overflow[17] = float.PositiveInfinity;
        BFloat16[] bf16Dst = new BFloat16[32];

        // When: StoreTile validates invalid extents and non-finite BF16 conversion on wide and portable paths.
        Action[] invalidCalls =
        [
            () => SimdGemmTileEpilogue.StoreTile<float>(small, 4, 8, default, 0, validDst, 0, 8, useWide: true),
            () => SimdGemmTileEpilogue.StoreTile<float>(scratch, 4, 8, default, 0, small, 0, 8, useWide: true),
            () => SimdGemmTileEpilogue.StoreTile<float>(scratch, 4, 8, small, 0, validDst, 0, 8, useWide: true),
            () => SimdGemmTileEpilogue.StoreTile<float>(scratch, 0, 8, default, 0, validDst, 0, 8, useWide: true),
            () => SimdGemmTileEpilogue.StoreTile<float>(scratch, 4, 8, default, 0, validDst, -1, 8, useWide: false),
        ];

        // Then: Invalid extents throw ArgumentException and non-finite BF16 values throw KernelException.
        foreach (Action call in invalidCalls)
        {
            Assert.Throws<ArgumentException>(call);
        }

        Assert.Throws<KernelException>(() =>
            SimdGemmTileEpilogue.StoreTile<BFloat16>(overflow, 1, 32, default, 0, bf16Dst, 0, 32, useWide: true)
        );
        Assert.Throws<KernelException>(() =>
            SimdGemmTileEpilogue.StoreTile<BFloat16>(overflow, 1, 32, default, 0, bf16Dst, 0, 32, useWide: false)
        );
    }

    /// <summary>Verifies row-blocked entry guards reject invalid ranges without mutating output.</summary>
    /// <param name="isForward">True for ExecuteForwardWithWidth; false for ExecuteMatrixMultiplyWithWidth.</param>
    /// <param name="rows">Row count under test (0 and 7 below BlockedBatchThreshold).</param>
    /// <param name="shared">Shared K dimension under test.</param>
    /// <param name="cols">Output N width under test.</param>
    /// <param name="degree">Worker cap under test.</param>
    [Theory]
    [InlineData(false, 0, 2, 2, 1, Label = "dx-entry-rows-zero")]
    [InlineData(false, 7, 2, 2, 1, Label = "dx-entry-rows-below-threshold")]
    [InlineData(false, 8, 0, 2, 1, Label = "dx-entry-shared-zero")]
    [InlineData(false, 8, 2, 0, 1, Label = "dx-entry-cols-zero")]
    [InlineData(false, 8, 2, 2, -1, Label = "dx-entry-degree-negative")]
    [InlineData(true, 0, 2, 2, 1, Label = "fwd-entry-batch-zero")]
    [InlineData(true, 7, 2, 2, 1, Label = "fwd-entry-batch-below-threshold")]
    [InlineData(true, 8, 0, 2, 1, Label = "fwd-entry-input-zero")]
    [InlineData(true, 8, 2, 0, 1, Label = "fwd-entry-output-zero")]
    [InlineData(true, 8, 2, 2, -1, Label = "fwd-entry-degree-negative")]
    public void ShouldRejectOutOfRangeArgumentsWhenRowGemmEntryRuns(
        bool isForward,
        int rows,
        int shared,
        int cols,
        int degree
    )
    {
        // Given: A sentinel destination buffer paired with invalid dimensions.
        float[] sentinel = [1.5F, -2.5F, 3.5F, -4.5F];
        float[] valid = new float[64];

        // When: Row-blocked MatMul or Forward entry validates dimensions.
        void Action()
        {
            if (isForward)
            {
                SimdGemmRowBlockedExecution.ExecuteForwardWithWidth<float>(
                    valid,
                    rows,
                    shared,
                    valid,
                    cols,
                    default,
                    sentinel,
                    degree,
                    useWide: false
                );
            }
            else
            {
                SimdGemmRowBlockedExecution.ExecuteMatrixMultiplyWithWidth<float>(
                    valid,
                    rows,
                    shared,
                    valid,
                    cols,
                    sentinel,
                    degree,
                    useWide: false
                );
            }
        }

        // Then: ArgumentOutOfRangeException is thrown and the sentinel buffer stays unmodified.
        Assert.Throws<ArgumentOutOfRangeException>(Action);
        Assert.Equal(ToBits([1.5F, -2.5F, 3.5F, -4.5F]), ToBits(sentinel));
    }

    /// <summary>Verifies row-blocked entry and owner-slice guards reject short buffers and bad owners.</summary>
    [Fact]
    public void ShouldRejectShortBuffersAndInvalidOwnersWhenRowGemmGuardsRun()
    {
        // Given: Valid 8x4x4 buffers alongside intentionally short operand, bias, and worker scratch buffers.
        float[] valid = new float[32];
        float[] small = new float[4];
        SimdGemmWorkerBuffers full = new(
            new float[SimdGemmTileSizes.APackFloats],
            new float[SimdGemmTileSizes.BPackFloats],
            new float[SimdGemmTileSizes.CScratchFloats]
        );
        SimdGemmWorkerBuffers shortC = new(full.APack, full.BPack, small);

        // When: Entry and owner-slice guards validate short buffers and invalid owner indices.
        Action[] bufferCalls =
        [
            () =>
                SimdGemmRowBlockedExecution.ExecuteMatrixMultiplyWithWidth<float>(
                    small,
                    8,
                    4,
                    valid,
                    4,
                    valid,
                    1,
                    false
                ),
            () =>
                SimdGemmRowBlockedExecution.ExecuteMatrixMultiplyWithWidth<float>(
                    valid,
                    8,
                    4,
                    small,
                    4,
                    valid,
                    1,
                    false
                ),
            () =>
                SimdGemmRowBlockedExecution.ExecuteMatrixMultiplyWithWidth<float>(
                    valid,
                    8,
                    4,
                    valid,
                    4,
                    small,
                    1,
                    false
                ),
            () =>
                SimdGemmRowBlockedExecution.ExecuteForwardWithWidth<float>(
                    valid,
                    8,
                    4,
                    valid,
                    4,
                    small.AsMemory(0, 2),
                    valid,
                    1,
                    false
                ),
            () => CallOwnerSlice(valid, owner: 0, owners: 1, shortC),
        ];

        // Then: Short buffers throw ArgumentException and bad owners throw ArgumentOutOfRangeException.
        foreach (Action call in bufferCalls)
        {
            Assert.Throws<ArgumentException>(call);
        }

        Assert.Throws<ArgumentOutOfRangeException>(() => CallOwnerSlice(valid, owner: 1, owners: 1, full));
        Assert.Throws<ArgumentOutOfRangeException>(() => CallOwnerSlice(valid, owner: 0, owners: 0, full));
    }

    private static void RunFwd(
        float[] input,
        int batch,
        int inW,
        float[] weight,
        int outW,
        float[] bias,
        float[] dst,
        int degree,
        SimdGemmWorkspace ws
    ) =>
        SimdProjectionExecution.ProjectRowsWithBias<float>(
            input,
            batch,
            inW,
            weight,
            outW,
            bias,
            dst,
            degree,
            workspace: ws
        );

    private static void PackTransposed(float[] src, int stride, int rowStart, int rowLen, int width, float[] dst) =>
        SimdGemmTransposedPacking.PackRowMajorTransposedPanels<float>(src, stride, rowStart, rowLen, 0, 8, width, dst);

    private static void PackScalar(float[] src, int stride, int rowStart, int rowLen, int width, float[] dst) =>
        SimdGemmTransposedScalarPacking.PackTransposedScalar<float>(src, stride, rowStart, rowLen, 0, 8, width, dst);

    private static void CallOwnerSlice(float[] valid, int owner, int owners, SimdGemmWorkerBuffers buffers) =>
        SimdGemmRowBlockedDriver.ExecuteOwnerSlice<float>(
            valid,
            8,
            4,
            valid,
            4,
            default,
            valid,
            owner,
            owners,
            true,
            false,
            buffers
        );
}
