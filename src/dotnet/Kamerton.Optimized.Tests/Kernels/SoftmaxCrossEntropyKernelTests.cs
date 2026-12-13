using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.KernelSet;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;
using OptimizedKernelSet = Kamerton.Optimized.Kernels.KernelSet.OptimizedKernelSet<float>;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Verifies stable dotnet_optimized softmax-cross-entropy forward and reverse evaluation.</summary>
public sealed class SoftmaxCrossEntropyKernelTests
{
    /// <summary>Verifies uniform logits produce exact probabilities, loss, and logits gradient.</summary>
    [Fact]
    public void ShouldComputeExpectedGradientWhenUniformLogitsUseMatchingCache()
    {
        // Given: One two-class row with class zero selected.
        OptimizedKernelSet kernels = CreateKernelSet();
        KernelExecutionScope scope = Scope();
        KernelForwardExecution<FloatTensor, SoftmaxCrossEntropyForwardCache> forward =
            kernels.SoftmaxCrossEntropyForward(ContiguousView([0, 0], [1, 2]), ContiguousClassIndex([0], [1]), scope);

        // When: Backward consumes the exact cached probabilities and class indices.
        KernelExecution<FloatTensor> backward = kernels.SoftmaxCrossEntropyBackward(
            forward.Cache,
            ContiguousView([1], []),
            scope
        );

        // Then: Mean loss, probabilities, and derivative match stable softmax equations.
        Assert.Equal(MathF.Log(2.0F), forward.Value.Values[0]);
        Assert.Equal(0.5F, forward.Cache.SoftmaxProbability.Values[0]);
        Assert.Equal(0.5F, forward.Cache.SoftmaxProbability.Values[1]);
        Assert.Equal(-0.5F, backward.Value.Values[0]);
        Assert.Equal(0.5F, backward.Value.Values[1]);
    }

    /// <summary>Verifies mean loss and reverse scaling both divide by batch size.</summary>
    [Fact]
    public void ShouldScaleMeanLossAndGradientWhenBatchContainsTwoDistinctRows()
    {
        // Given: Two offset-distinct uniform rows, opposite labels, and upstream gradient three.
        OptimizedKernelSet kernels = CreateKernelSet();
        KernelExecutionScope scope = Scope();
        KernelForwardExecution<FloatTensor, SoftmaxCrossEntropyForwardCache> forward =
            kernels.SoftmaxCrossEntropyForward(
                ContiguousView([0, 0, 100, 100], [2, 2]),
                ContiguousClassIndex([0, 1], [2]),
                scope
            );

        // When: Backward differentiates the batch-mean loss with non-unit upstream scale.
        KernelExecution<FloatTensor> backward = kernels.SoftmaxCrossEntropyBackward(
            forward.Cache,
            ContiguousView([3], []),
            scope
        );

        // Then: The row-loss mean and every (probability-onehot)/batch term are exact.
        Assert.Equal(MathF.Log(2.0F), forward.Value.Values[0]);
        Assert.Equal(-0.75F, backward.Value.Values[0]);
        Assert.Equal(0.75F, backward.Value.Values[1]);
        Assert.Equal(0.75F, backward.Value.Values[2]);
        Assert.Equal(-0.75F, backward.Value.Values[3]);
    }

    /// <summary>Verifies max shifting keeps large finite logits inside the valid domain.</summary>
    [Fact]
    public void ShouldRemainFiniteWhenLogitsHaveLargeCommonOffset()
    {
        // Given: Logits whose direct exponential would overflow fp32.
        OptimizedKernelSet kernels = CreateKernelSet();

        // When: Forward subtracts the row maximum before MathF.Exp.
        KernelForwardExecution<FloatTensor, SoftmaxCrossEntropyForwardCache> result =
            kernels.SoftmaxCrossEntropyForward(
                ContiguousView([1000, 1000], [1, 2]),
                ContiguousClassIndex([1], [1]),
                Scope()
            );

        // Then: Stable loss and probabilities remain finite and exact for equal logits.
        Assert.Equal(MathF.Log(2.0F), result.Value.Values[0]);
        Assert.Equal(0.5F, result.Cache.SoftmaxProbability.Values[0]);
        Assert.Equal(0.5F, result.Cache.SoftmaxProbability.Values[1]);
    }

    /// <summary>Verifies vector row reductions and a selected tail class agree.</summary>
    [Fact]
    public void ShouldComputeExpectedTailWhenClassWidthExceedsOneVector()
    {
        // Given: Uniform logits one class wider than the resolved SIMD vector.
        int classCount = SimdExecution.LaneCount + 1;
        float[] logits = new float[classCount];
        uint selectedClass = checked((uint)(classCount - 1));
        OptimizedKernelSet kernels = CreateKernelSet();
        KernelExecutionScope scope = Scope();
        KernelForwardExecution<FloatTensor, SoftmaxCrossEntropyForwardCache> forward =
            kernels.SoftmaxCrossEntropyForward(
                ContiguousView(logits, [1, checked((ulong)classCount)]),
                ContiguousClassIndex([selectedClass], [1]),
                scope
            );

        // When: Backward updates the selected class in the scalar tail.
        KernelExecution<FloatTensor> backward = kernels.SoftmaxCrossEntropyBackward(
            forward.Cache,
            ContiguousView([1], []),
            scope
        );

        // Then: Every probability is uniform and only the selected tail subtracts one.
        float probability = 1.0F / classCount;
        Assert.All(forward.Cache.SoftmaxProbability.Values.ToArray(), value => Assert.Equal(probability, value));
        for (int index = 0; index < classCount - 1; index++)
        {
            Assert.Equal(probability, backward.Value.Values[index]);
        }

        Assert.Equal(probability - 1.0F, backward.Value.Values[classCount - 1]);
    }

    /// <summary>Verifies operation and reduction routes are complete and materialization-free.</summary>
    [Fact]
    public void ShouldReportExactRoutesWhenSoftmaxPairExecutes()
    {
        // Given: One valid softmax-loss invocation and the resolved SIMD lane count.
        OptimizedKernelSet kernels = CreateKernelSet();
        KernelExecutionScope scope = Scope();
        int laneCount = SimdExecution.LaneCount;
        KernelForwardExecution<FloatTensor, SoftmaxCrossEntropyForwardCache> forward =
            kernels.SoftmaxCrossEntropyForward(ContiguousView([0, 0], [1, 2]), ContiguousClassIndex([0], [1]), scope);

        // When: The matching reverse operation executes from the forward cache.
        KernelExecution<FloatTensor> backward = kernels.SoftmaxCrossEntropyBackward(
            forward.Cache,
            ContiguousView([1], []),
            scope
        );

        // Then: ARCH IDs and exact row/loss reduction routes are disclosed.
        Assert.Equal("softmax_cross_entropy_forward", forward.Receipt.OperationId);
        Assert.Equal("softmax_cross_entropy_backward", backward.Receipt.OperationId);
        Assert.Equal(
            $"vector_{laneCount}_lane_chunk_max_then_ascending_lane_max_then_scalar_tail;"
                + $"scalar_mathf_exp;vector_{laneCount}_lane_chunk_sum_then_ascending_lane_sum_then_scalar_tail",
            forward.Receipt.Route.SoftmaxRowReductionRouteIdentity
        );
        Assert.Equal(
            "batch_ascending_fp32_row_loss_sum_then_divide",
            forward.Receipt.Route.SoftmaxLossReductionRouteIdentity
        );
        Assert.Equal(0, forward.Receipt.MaterializationRecordCount);
        Assert.Equal(0, backward.Receipt.MaterializationRecordCount);
    }

    /// <summary>Verifies class-index storage is borrowed into the matching forward cache.</summary>
    [Fact]
    public void ShouldRetainClassStorageIdentityWhenForwardBindsUint32Input()
    {
        // Given: One engine-owned uint32 allocation and its direct binding.
        OwnedTensorStorage<uint> storage = OwnedTensorStorage<uint>.TakeOwnership([0]);
        TensorViewBinding classIndex = TensorViewBinding.Create(
            storage,
            Kamerton.Contracts.Semantics.TensorViewDescriptor.CreateContiguous(
                new Kamerton.Contracts.Semantics.TensorShape([1]),
                storage.Extent,
                storage.Identity,
                Kamerton.Contracts.Semantics.ElementDType.Unsigned32
            )
        );

        // When: Softmax forward retains its exact authenticated class-index tensor.
        KernelForwardExecution<FloatTensor, SoftmaxCrossEntropyForwardCache> result = CreateKernelSet()
            .SoftmaxCrossEntropyForward(ContiguousView([0], [1, 1]), classIndex, Scope());

        // Then: No cloned uint32 allocation is substituted into the cache.
        Assert.Equal(storage.Identity, result.Cache.ClassIndex.StorageIdentity);
        Assert.Equal(0, result.Receipt.MaterializationRecordCount);
    }

    /// <summary>Verifies out-of-range class indices fail before exponentiation.</summary>
    [Fact]
    public void ShouldRejectWhenClassIndexIsOutsideOutputWidth()
    {
        // Given: One two-class row with class index two.

        // When: Forward validates every exact uint32 class index.
        KernelException error = Assert.Throws<KernelException>(() =>
            CreateKernelSet()
                .SoftmaxCrossEntropyForward(ContiguousView([0, 0], [1, 2]), ContiguousClassIndex([2], [1]), Scope())
        );

        // Then: The stable range refusal is reported.
        Assert.Equal(KernelException.ClassIndexOutOfRange, error.Code);
    }

    /// <summary>Verifies class indices cannot silently use fp32 storage.</summary>
    [Fact]
    public void ShouldRejectWhenClassIndexStorageIsNotUint32()
    {
        // Given: A numerically integral class index represented as fp32.

        // When: The typed outer seam binds the class-index input.
        KernelException error = Assert.Throws<KernelException>(() =>
            CreateKernelSet()
                .SoftmaxCrossEntropyForward(ContiguousView([0, 0], [1, 2]), ContiguousView([0], [1]), Scope())
        );

        // Then: Silent dtype substitution is refused.
        Assert.Equal(KernelException.UnsupportedViewOrDType, error.Code);
    }

    /// <summary>Verifies softmax-loss caches cannot cross optimized engine instances.</summary>
    [Fact]
    public void ShouldRejectWhenSoftmaxCacheBelongsToAnotherEngine()
    {
        // Given: A softmax cache created by one kernel-set instance.
        OptimizedKernelSet first = CreateKernelSet();
        KernelExecutionScope scope = Scope();
        SoftmaxCrossEntropyForwardCache cache = first
            .SoftmaxCrossEntropyForward(ContiguousView([0], [1, 1]), ContiguousClassIndex([0], [1]), scope)
            .Cache;

        // When: Another kernel set attempts to consume it.
        KernelException error = Assert.Throws<KernelException>(() =>
            CreateKernelSet().SoftmaxCrossEntropyBackward(cache, ContiguousView([1], []), scope)
        );

        // Then: Cache provenance fails closed.
        Assert.Equal(KernelException.StaleOrMissingCache, error.Code);
    }

    /// <summary>
    /// Verifies compensated binary32 log1p preserves tiny non-maximum tails, retains tied maxima at 1.0F,
    /// pins the non-maximum-first denominator summation order (1.0F + S_other), and matches independent
    /// binary64 reference math within 2 ULPs across 4-column and SIMD-plus-tail rows.
    /// </summary>
    /// <param name="useBFloat16">Whether logits are stored in BF16 instead of FP32.</param>
    [Theory]
    [InlineData(false, Label = "fp32-compensated-log1p")]
    [InlineData(true, Label = "bf16-compensated-log1p")]
    public void ShouldPreserveBinary32Log1pPrecisionWhenMultiColumnAndSimdTailRowsExecute(bool useBFloat16)
    {
        // Given: Four test rows (all values exact in both FP32 and BF16):
        // - tinyTailRow: S_other < 2^-24 absorbs completely into 1.0F before MathF.Log.
        // - tiedMaximumRow: tied maxima at columns 1 and 3 so column 3 still contributes 1.0F.
        // - summationOrderRow: [0, -17, -17, -17] where each exp(-17) < 0.5 ULP(1.0F), so left-to-right
        //   (((1 + e) + e) + e) stays 1.0F (p_0 == 1.0F), whereas 1.0F + S_other yields Z > 1.0F and p_0 < 1.0F.
        // - wideRow: spans full SIMD vector lanes plus scalar tail with tiny non-maximum exponentials.
        float[] tinyTailRow = [-18.0F, 0.0F, -20.0F, -22.0F];
        float[] tiedMaximumRow = [-18.0F, 0.0F, -20.0F, 0.0F];
        float[] summationOrderRow = [0.0F, -17.0F, -17.0F, -17.0F];
        int wideWidth = SimdExecution.LaneCount + 3;
        float[] wideRow = new float[wideWidth];
        Array.Fill(wideRow, -20.0F);
        wideRow[1] = 0.0F;
        wideRow[wideWidth - 1] = -18.0F;

        float naiveTinySum = MathF.Exp(-18.0F) + MathF.Exp(-20.0F) + MathF.Exp(-22.0F);
        Assert.Equal(0.0F, MathF.Log(1.0F + naiveTinySum));
        float singleTail = MathF.Exp(-17.0F);
        Assert.Equal(1.0F, (((1.0F + singleTail) + singleTail) + singleTail));

        // When: Each single-row case executes through SoftmaxCrossEntropyKernel.Forward<TStorage>.
        SoftmaxCrossEntropyForwardResult tinyResult = ForwardSingleRow(tinyTailRow, 1U, useBFloat16);
        SoftmaxCrossEntropyForwardResult tiedResult = ForwardSingleRow(tiedMaximumRow, 1U, useBFloat16);
        SoftmaxCrossEntropyForwardResult orderedResult = ForwardSingleRow(summationOrderRow, 0U, useBFloat16);
        SoftmaxCrossEntropyForwardResult wideResult = ForwardSingleRow(wideRow, 1U, useBFloat16);

        // Then: Worst-case error budget is <= 2 binary32 ULPs (up to ~1 ULP from MathF.Exp on dominant terms,
        // plus <= 1 ULP across the non-maximum float additions and compensated log1p evaluation).
        double expectedTinyLoss64 = Math.Log(1.0 + Math.Exp(-18.0) + Math.Exp(-20.0) + Math.Exp(-22.0));
        Assert.True(tinyResult.Loss.Values[0] > 0.0F);
        AssertWithinUlps(tinyResult.Loss.Values[0], expectedTinyLoss64, maximumUlps: 2);

        double expectedTiedLoss64 = Math.Log(2.0 + Math.Exp(-18.0) + Math.Exp(-20.0));
        AssertWithinUlps(tiedResult.Loss.Values[0], expectedTiedLoss64, maximumUlps: 2);
        AssertWithinUlps(
            tiedResult.SoftmaxProbability.Values[1],
            1.0 / (2.0 + Math.Exp(-18.0) + Math.Exp(-20.0)),
            maximumUlps: 2
        );
        AssertWithinUlps(
            tiedResult.SoftmaxProbability.Values[3],
            1.0 / (2.0 + Math.Exp(-18.0) + Math.Exp(-20.0)),
            maximumUlps: 2
        );

        double expectedOrderedNonMax64 = 3.0 * Math.Exp(-17.0);
        double expectedOrderedDenominator64 = 1.0 + expectedOrderedNonMax64;
        Assert.True(orderedResult.Loss.Values[0] > 0.0F);
        AssertWithinUlps(orderedResult.Loss.Values[0], Math.Log(expectedOrderedDenominator64), maximumUlps: 2);
        Assert.True(orderedResult.SoftmaxProbability.Values[0] < 1.0F);
        AssertWithinUlps(
            orderedResult.SoftmaxProbability.Values[0],
            1.0 / expectedOrderedDenominator64,
            maximumUlps: 2
        );

        double expectedWideNonMax64 = (wideWidth - 2) * Math.Exp(-20.0) + Math.Exp(-18.0);
        double expectedWideLoss64 = Math.Log(1.0 + expectedWideNonMax64);
        Assert.True(wideResult.Loss.Values[0] > 0.0F);
        AssertWithinUlps(wideResult.Loss.Values[0], expectedWideLoss64, maximumUlps: 2);
    }

    private static SoftmaxCrossEntropyForwardResult ForwardSingleRow(
        float[] rowValues,
        uint selectedClass,
        bool useBFloat16
    )
    {
        TensorShape rowShape = new([1UL, checked((ulong)rowValues.Length)]);
        uint[] targetValues = [selectedClass];
        UInt32Tensor target = UInt32Tensor.BorrowOwnedStorage(
            targetValues,
            new TensorShape([1UL]),
            StorageIdentity.ForOwner(targetValues),
            "Class index"
        );
        if (useBFloat16)
        {
            BFloat16[] converted = new BFloat16[rowValues.Length];
            for (int index = 0; index < rowValues.Length; index++)
            {
                converted[index] = BFloat16.CreateChecked(rowValues[index]);
            }

            FloatTensor<BFloat16> bfloat16Logits = FloatTensor<BFloat16>.TakeOwnership(converted, rowShape, "Logits");
            return SoftmaxCrossEntropyKernel.Forward(bfloat16Logits, target);
        }

        FloatTensor float32Logits = FloatTensor.TakeOwnership((float[])rowValues.Clone(), rowShape, "Logits");
        return SoftmaxCrossEntropyKernel.Forward(float32Logits, target);
    }

    private static void AssertWithinUlps(float actual, double reference64, int maximumUlps)
    {
        float reference32 = (float)reference64;
        int distance = Math.Abs(BitConverter.SingleToInt32Bits(actual) - BitConverter.SingleToInt32Bits(reference32));
        Assert.True(
            distance <= maximumUlps,
            $"Expected {actual:G9} within {maximumUlps} ULP of binary64 reference {reference64:G17} "
                + $"(nearest binary32 {reference32:G9}, actual ULP distance {distance})."
        );
    }
}
