using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Verifies dotnet_optimized's optimized mean-squared-error operation pair.</summary>
public sealed class MeanSquaredErrorKernelTests
{
    /// <summary>Verifies the forward denominator covers vector and tail elements.</summary>
    [Fact]
    public void ShouldAverageEveryPredictionElementWhenMseForwardRuns()
    {
        // Given: Vector-plus-tail predictions whose error is exactly one everywhere.
        int elementCount = SimdExecution.LaneCount + 3;
        FloatTensor prediction = FilledTensor(elementCount, 2.0F);
        FloatTensor target = FilledTensor(elementCount, 1.0F);

        // When: Mean-squared-error forward executes its fixed SIMD reduction route.
        FloatTensor loss = MeanSquaredErrorKernel.Forward(prediction, target);

        // Then: The fresh rank-zero fp32 result is exactly one.
        Assert.Equal(0, loss.Shape.Rank);
        Assert.Equal(1.0F, loss.Values[0]);
        Assert.NotSame(prediction.StorageIdentity, loss.StorageIdentity);
        Assert.NotSame(target.StorageIdentity, loss.StorageIdentity);
    }

    /// <summary>Verifies factor two, element count, and upstream derivative in reverse mode.</summary>
    [Fact]
    public void ShouldApplyCompleteDerivativeWhenMseBackwardRuns()
    {
        // Given: Vector-plus-tail unit errors and a nonunit upstream gradient.
        int elementCount = SimdExecution.LaneCount + 3;
        FloatTensor prediction = FilledTensor(elementCount, 2.0F);
        FloatTensor target = FilledTensor(elementCount, 1.0F);
        FloatTensor upstream = FloatTensor.Scalar(0.5F);

        // When: Mean-squared-error backward evaluates every prediction element.
        FloatTensor gradient = MeanSquaredErrorKernel.Backward(prediction, target, upstream);

        // Then: Each result is (2 * error / N) * upstream.
        float expected = 1.0F / elementCount;
        Assert.All(gradient.Values.ToArray(), value => Assert.Equal(expected, value));
        Assert.Equal(prediction.Shape, gradient.Shape);
    }

    /// <summary>Verifies overflowing finite arithmetic refuses without a published tensor.</summary>
    [Fact]
    public void ShouldRefuseWhenMseForwardWouldPublishNonFiniteLoss()
    {
        // Given: Finite operands whose squared difference overflows fp32.
        FloatTensor prediction = FilledTensor(SimdExecution.LaneCount + 1, float.MaxValue);
        FloatTensor target = FilledTensor(SimdExecution.LaneCount + 1, -float.MaxValue);

        // When: The route evaluates the loss.
        KernelException error = Assert.Throws<KernelException>(() =>
            MeanSquaredErrorKernel.Forward(prediction, target)
        );

        // Then: Atomic finite-output validation returns the stable refusal.
        Assert.Equal(KernelException.NonFinite, error.Code);
    }

    /// <summary>Verifies coupled prediction and target shapes must match exactly.</summary>
    [Fact]
    public void ShouldRejectWhenMseOperandShapesDiffer()
    {
        // Given: Equal element values arranged under different logical shapes.
        FloatTensor prediction = FloatTensor.Create([1.0F, 2.0F], new TensorShape([2]));
        FloatTensor target = FloatTensor.Create([1.0F, 2.0F], new TensorShape([1, 2]));

        // When: MSE validates the coupled operands.
        KernelException error = Assert.Throws<KernelException>(() =>
            MeanSquaredErrorKernel.Forward(prediction, target)
        );

        // Then: A stable shape refusal precedes numerical work.
        Assert.Equal(KernelException.ShapeMismatch, error.Code);
    }

    /// <summary>Verifies the upstream loss derivative must be a scalar.</summary>
    [Fact]
    public void ShouldRejectWhenMseLossGradientIsNotScalar()
    {
        // Given: Valid prediction operands and a rank-one upstream derivative.
        FloatTensor prediction = FilledTensor(2, 2.0F);
        FloatTensor target = FilledTensor(2, 1.0F);
        FloatTensor upstream = FilledTensor(1, 1.0F);

        // When: MSE backward validates the loss-gradient boundary.
        KernelException error = Assert.Throws<KernelException>(() =>
            MeanSquaredErrorKernel.Backward(prediction, target, upstream)
        );

        // Then: The rank refusal is returned before output allocation.
        Assert.Equal(KernelException.RankMismatch, error.Code);
    }

    private static FloatTensor FilledTensor(int elementCount, float value)
    {
        float[] values = new float[elementCount];
        Array.Fill(values, value);
        return FloatTensor.Create(values, new TensorShape([checked((ulong)elementCount)]));
    }
}
