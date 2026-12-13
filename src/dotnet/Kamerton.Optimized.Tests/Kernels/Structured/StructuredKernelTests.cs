using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;
using DenseBackwardResult = Kamerton.Optimized.Kernels.DenseBackwardResult<float>;
using DenseForwardCache = Kamerton.Optimized.Kernels.KernelSet.DenseForwardCache<float>;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;
using OptimizedKernelSet = Kamerton.Optimized.Kernels.KernelSet.OptimizedKernelSet<float>;
using ProjectionBackwardResult = Kamerton.Optimized.Kernels.ProjectionBackwardResult<float>;
using RmsNormBackwardResult = Kamerton.Optimized.Kernels.RmsNormBackwardResult<float>;
using RmsNormForwardCache = Kamerton.Optimized.Kernels.KernelSet.RmsNormForwardCache<float>;

namespace Kamerton.Optimized.Tests.Kernels.Structured;

/// <summary>Verifies dotnet_optimized matrix, dense, and RMSNorm numerical mechanisms.</summary>
public sealed class StructuredKernelTests
{
    /// <summary>Verifies row-major vector tiles preserve the matrix product equation.</summary>
    [Fact]
    public void ShouldComputeExpectedProductWhenMatricesAreCompatible()
    {
        // Given: Two direct row-major matrices with a shared dimension of three.
        TensorViewBinding left = ContiguousView([1, 2, 3, 4, 5, 6], [2, 3]);
        TensorViewBinding right = ContiguousView([7, 8, 9, 10, 11, 12], [3, 2]);

        // When: The optimized matrix route multiplies them.
        KernelExecution<FloatTensor> result = CreateKernelSet().MatrixMultiplication(left, right, Scope());

        // Then: Each output is the declared shared-dimension dot product.
        Assert.Equal(new float[] { 58, 64, 139, 154 }, result.Value.Values.ToArray());
        Assert.Equal(new ulong[] { 2, 2 }, result.Value.Shape.Dimensions.ToArray());
        Assert.Equal("matrix_multiplication", result.Receipt.OperationId);
    }

    /// <summary>Verifies canonical graph weights execute as a direct logical transpose.</summary>
    [Fact]
    public void ShouldComputeProjectionAndGradientsWhenWeightUsesOutputInputStorage()
    {
        // Given: A two-row input and one canonical [output,input] parameter tensor.
        OptimizedKernelSet kernels = CreateKernelSet();
        KernelExecutionScope scope = Scope();
        TensorViewBinding input = ContiguousView([1, 2, 3, 4], [2, 2]);
        TensorViewBinding weight = ContiguousView([5, 6, 7, 8, 9, 10], [3, 2]);

        // When: Graph projection forward and reverse use the same physical weight allocation.
        KernelExecution<FloatTensor> forward = kernels.ProjectionForward(input, weight, scope);
        KernelExecution<ProjectionBackwardResult> backward = kernels.ProjectionBackward(
            input,
            weight,
            ContiguousView([1, 2, 3, 4, 5, 6], [2, 3]),
            scope
        );

        // Then: Values match the bias-free equations and the transpose is directly receipted.
        Assert.Equal(new float[] { 17, 23, 29, 39, 53, 67 }, forward.Value.Values.ToArray());
        Assert.Equal(new float[] { 46, 52, 109, 124 }, backward.Value.InputGradient.Values.ToArray());
        Assert.Equal(new float[] { 13, 18, 17, 24, 21, 30 }, backward.Value.WeightGradient.Values.ToArray());
        Assert.Equal(TensorViewClass.TransposedOrPermutedZeroOffset, forward.Receipt.InputViewClasses[1]);
        Assert.Equal(2, backward.Receipts.Count);
        Assert.All(backward.Receipts, receipt =>
        {
            Assert.Equal("matrix_multiplication", receipt.OperationId);
            Assert.Same(scope, receipt.Scope);
            Assert.Same(forward.Receipt.Route, receipt.Route);
            Assert.Equal("direct_execution", receipt.ExecutionDisposition);
            Assert.Equal(0, receipt.MaterializationRecordCount);
            Assert.Null(receipt.CacheSequence);
        });
        Assert.Equal(
            [TensorViewClass.ContiguousZeroOffsetRowMajor, TensorViewClass.ContiguousZeroOffsetRowMajor],
            backward.Receipts[0].InputViewClasses
        );
        Assert.Equal(
            [TensorViewClass.TransposedOrPermutedZeroOffset, TensorViewClass.ContiguousZeroOffsetRowMajor],
            backward.Receipts[1].InputViewClasses
        );
        Assert.Equal(0, forward.Receipt.MaterializationRecordCount);
        Assert.Contains(
            $"independent_batch_rows_output_ascending_vector_{SimdExecution.LaneCount}_lane_shared_dot_blocked_fma_ge8",
            forward.Receipt.Route.GraphProjectionRouteIdentity,
            StringComparison.Ordinal
        );
        Assert.Contains(
            $"input_gradient_row_column_vector_{SimdExecution.LaneCount}_lane_tiles_blocked_fma_ge8",
            forward.Receipt.Route.GraphProjectionRouteIdentity,
            StringComparison.Ordinal
        );
        Assert.Contains(
            $"independent_parameter_rows_batch_ascending_vector_{SimdExecution.LaneCount}_lane_blocked_fma_ge8_accumulation",
            forward.Receipt.Route.GraphProjectionRouteIdentity,
            StringComparison.Ordinal
        );
    }

    /// <summary>Verifies affine forward and all three reverse derivatives.</summary>
    [Fact]
    public void ShouldComputeExpectedGradientsWhenDenseCacheMatchesBackward()
    {
        // Given: A two-row input, three-output affine projection, and matching upstream gradient.
        OptimizedKernelSet kernels = CreateKernelSet();
        KernelExecutionScope scope = Scope();
        TensorViewBinding input = ContiguousView([1, 2, 3, 4], [2, 2]);
        TensorViewBinding weight = ContiguousView([5, 6, 7, 8, 9, 10], [3, 2]);
        TensorViewBinding bias = ContiguousView([0.5F, 1.0F, 1.5F], [3]);
        KernelForwardExecution<FloatTensor, DenseForwardCache> forward = kernels.DenseForward(
            input,
            weight,
            bias,
            scope
        );

        // When: Dense backward consumes the exact forward cache.
        KernelExecution<DenseBackwardResult> backward = kernels.DenseBackward(
            forward.Cache,
            ContiguousView([1, 2, 3, 4, 5, 6], [2, 3]),
            scope
        );

        // Then: Forward and input, weight, and bias derivatives match the affine equations.
        Assert.Equal(new float[] { 17.5F, 24, 30.5F, 39.5F, 54, 68.5F }, forward.Value.Values.ToArray());
        Assert.Equal(new float[] { 46, 52, 109, 124 }, backward.Value.InputGradient.Values.ToArray());
        Assert.Equal(new float[] { 13, 18, 17, 24, 21, 30 }, backward.Value.WeightGradient.Values.ToArray());
        Assert.Equal(new float[] { 5, 7, 9 }, backward.Value.BiasGradient.Values.ToArray());
    }

    /// <summary>Verifies RMSNorm retains exact statistics and uses them in reverse evaluation.</summary>
    [Fact]
    public void ShouldComputeExpectedGradientsWhenRmsNormCacheMatchesBackward()
    {
        // Given: One row whose epsilon-adjusted mean square has an exact inverse root.
        OptimizedKernelSet kernels = CreateKernelSet();
        KernelExecutionScope scope = Scope();
        KernelForwardExecution<FloatTensor, RmsNormForwardCache> forward = kernels.RmsNormForward(
            ContiguousView([3, 4], [1, 2]),
            ContiguousView([1, 2], [2]),
            3.5,
            scope
        );

        // When: RMSNorm backward consumes the exact retained inverse-root statistic.
        KernelExecution<RmsNormBackwardResult> backward = kernels.RmsNormBackward(
            forward.Cache,
            ContiguousView([2, 3], [1, 2]),
            scope
        );

        // Then: The normalized values, statistics, and both gradients match the equations.
        Assert.Equal(0.75F, forward.Value.Values[0]);
        Assert.Equal(2.0F, forward.Value.Values[1]);
        Assert.Equal(12.5F, forward.Cache.MeanSquare.Values[0]);
        Assert.Equal(0.25F, forward.Cache.InverseRootMeanSquare.Values[0]);
        Assert.Equal(new float[] { -0.203125F, 0.5625F }, backward.Value.InputGradient.Values.ToArray());
        Assert.Equal(1.5F, backward.Value.NormalizationScaleGradient.Values[0]);
        Assert.Equal(3.0F, backward.Value.NormalizationScaleGradient.Values[1]);
    }

    /// <summary>Verifies structured reductions expose their actual lane-dependent routes.</summary>
    [Fact]
    public void ShouldReportResolvedRoutesWhenStructuredKernelsExecute()
    {
        // Given: The resolved SIMD lane count and one valid matrix operation.
        OptimizedKernelSet kernels = CreateKernelSet();
        int laneCount = SimdExecution.LaneCount;

        // When: The route is captured and the operation executes directly.
        KernelExecution<FloatTensor> result = kernels.MatrixMultiplication(
            ContiguousView([1], [1, 1]),
            ContiguousView([1], [1, 1]),
            Scope()
        );

        // Then: Horizontal, matrix-tile, and batch accumulation orders are explicit.
        Assert.Equal(
            $"vector_{laneCount}_lane_accumulators_then_ascending_lane_sum_then_scalar_tail",
            result.Receipt.Route.HorizontalReductionRouteIdentity
        );
        Assert.Equal(
            $"independent_rows_column_vector_{laneCount}_lane_tiles_then_shared_ascending_blocked_fma_ge8",
            result.Receipt.Route.MatrixMultiplicationRouteIdentity
        );
        Assert.Equal(
            $"batch_ascending_vector_{laneCount}_lane_accumulation",
            result.Receipt.Route.BatchReductionRouteIdentity
        );
    }

    /// <summary>Verifies dimension mismatches fail before arithmetic starts.</summary>
    [Fact]
    public void ShouldRejectWhenMatrixSharedDimensionsDiffer()
    {
        // Given: Rank-two matrices with incompatible shared dimensions.
        TensorViewBinding left = ContiguousView([1, 2], [1, 2]);
        TensorViewBinding right = ContiguousView([1, 2, 3], [3, 1]);

        // When: Matrix multiplication validates its equation dimensions.
        KernelException error = Assert.Throws<KernelException>(() =>
            CreateKernelSet().MatrixMultiplication(left, right, Scope())
        );

        // Then: The stable dimension refusal is returned.
        Assert.Equal(KernelException.DimensionMismatch, error.Code);
    }

    /// <summary>Verifies epsilon must remain positive after fp32 conversion.</summary>
    [Theory]
    [InlineData(0.0, Label = "zero")]
    [InlineData(double.NaN, Label = "not_finite")]
    [InlineData(double.Epsilon, Label = "underflows_fp32")]
    public void ShouldRejectWhenRmsNormEpsilonIsInvalid(double epsilon)
    {
        // Given: A valid RMSNorm tensor pair and an invalid epsilon.
        TensorViewBinding residual = ContiguousView([1], [1, 1]);
        TensorViewBinding scale = ContiguousView([1], [1]);

        // When: RMSNorm validates the fp32 compute epsilon.
        KernelException error = Assert.Throws<KernelException>(() =>
            CreateKernelSet().RmsNormForward(residual, scale, epsilon, Scope())
        );

        // Then: The invalid epsilon is refused with a stable code.
        Assert.Equal(KernelException.InvalidEpsilon, error.Code);
    }

    /// <summary>Verifies an fp32-overflowed RMSNorm root argument fails closed.</summary>
    [Fact]
    public void ShouldRejectWhenRmsNormRootArgumentOverflows()
    {
        // Given: A finite residual square and epsilon whose fp32 sum overflows.
        TensorViewBinding residual = ContiguousView([1.1E19F], [1, 1]);
        TensorViewBinding scale = ContiguousView([1], [1]);

        // When: RMSNorm forms its fp32 root argument.
        KernelException error = Assert.Throws<KernelException>(() =>
            CreateKernelSet().RmsNormForward(residual, scale, 3.0E38, Scope())
        );

        // Then: The nonfinite intermediate is rejected before normalization.
        Assert.Equal(KernelException.NonFinite, error.Code);
    }

    /// <summary>Verifies dense forward caches cannot cross optimized engine instances.</summary>
    [Fact]
    public void ShouldRejectWhenDenseCacheBelongsToAnotherEngine()
    {
        // Given: A dense cache produced by one kernel-set instance.
        OptimizedKernelSet first = CreateKernelSet();
        KernelExecutionScope scope = Scope();
        DenseForwardCache cache = first
            .DenseForward(ContiguousView([1], [1, 1]), ContiguousView([1], [1, 1]), ContiguousView([0], [1]), scope)
            .Cache;

        // When: A second instance attempts to consume that cache.
        KernelException error = Assert.Throws<KernelException>(() =>
            CreateKernelSet().DenseBackward(cache, ContiguousView([1], [1, 1]), scope)
        );

        // Then: Cache ownership fails closed.
        Assert.Equal(KernelException.StaleOrMissingCache, error.Code);
    }
}
