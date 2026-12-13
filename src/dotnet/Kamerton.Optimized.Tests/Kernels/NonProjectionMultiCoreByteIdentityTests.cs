using System;
using System.Numerics;
using System.Runtime.InteropServices;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels;
using Xunit;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Verifies byte-for-byte identity between 1 and 16 workers across all non-projection kernels.</summary>
public sealed class NonProjectionMultiCoreByteIdentityTests
{
    private const int BatchSize = 64;
    private const int Width = 515;

    /// <summary>Verifies batch-1 rows stay on one worker so single-row latency never pays thread-pool cost.</summary>
    [Fact]
    public void ShouldKeepSingleWorkerWhenElementwiseBatchSizeIsOne()
    {
        // Given: A batch-1 row wider than the per-worker threshold and a 16-worker cap.
        int degree = ParallelRowExecution.EffectiveElementwiseDegree(rowCount: 1, rowWidth: 4096, maximumDegree: 16);
        // When: The elementwise degree is compared against multi-row work above the threshold.
        int multiRowDegree = ParallelRowExecution.EffectiveElementwiseDegree(
            rowCount: BatchSize,
            rowWidth: 512,
            maximumDegree: 16
        );
        // Then: Batch-1 stays serial on 1 worker while batch-64 width-512 scales to 16 workers.
        Assert.Equal(1, degree);
        Assert.Equal(16, multiRowDegree);
    }

    /// <summary>All non-projection kernel results must match bit for bit across one and sixteen workers.</summary>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public void ShouldPreserveAllBytesWhenOneAndSixteenWorkersExecuteNonProjectionKernels(bool bfloat16)
    {
        // Given: Identical multi-row tensors exceeding MinimumElementwiseWorkPerWorker with non-SIMD-aligned width.
        // When: Every non-projection kernel executes with 1 worker and with 16 workers for the selected storage type.
        // Then: Every output tensor and scalar loss matches bit-for-bit between 1 and 16 workers.
        if (bfloat16)
        {
            VerifyAllKernels<BFloat16>();
        }
        else
        {
            VerifyAllKernels<float>();
        }
    }

    private static void VerifyAllKernels<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        // Given: Deterministic finite multi-row inputs spanning 64 x 515 = 32,960 elements (16 active workers).
        Assert.Equal(16, ParallelRowExecution.EffectiveElementwiseDegree(BatchSize, Width, maximumDegree: 16));
        TensorShape shape = new([BatchSize, Width]);
        TensorShape scaleShape = new([Width]);
        FloatTensor<TStorage> first = CreateTensor<TStorage>(shape, seed: 3);
        FloatTensor<TStorage> second = CreateTensor<TStorage>(shape, seed: 11);
        FloatTensor<TStorage> upstream = CreateTensor<TStorage>(shape, seed: 19);
        FloatTensor<TStorage> scale = CreateTensor<TStorage>(scaleShape, seed: 7);
        FloatTensor lossGradient = FloatTensor.Scalar(0.75F);
        UInt32Tensor classIndex = CreateClassLabels();

        // When: Every non-projection kernel runs once with 1 worker and once with 16 workers.
        RmsNormForwardResult<TStorage> rms1 = RmsNormKernel.Forward(first, scale, 1.0E-5, maximumDegree: 1);
        RmsNormForwardResult<TStorage> rms16 = RmsNormKernel.Forward(first, scale, 1.0E-5, maximumDegree: 16);
        RmsNormBackwardResult<TStorage> rmsBwd1 = RmsNormKernel.Backward(
            first,
            scale,
            rms1.InverseRootMeanSquare,
            upstream,
            maximumDegree: 1
        );
        RmsNormBackwardResult<TStorage> rmsBwd16 = RmsNormKernel.Backward(
            first,
            scale,
            rms16.InverseRootMeanSquare,
            upstream,
            maximumDegree: 16
        );
        FloatTensor<TStorage> swiglu1 = SwiGluKernel.Forward(first, second, maximumDegree: 1);
        FloatTensor<TStorage> swiglu16 = SwiGluKernel.Forward(first, second, maximumDegree: 16);
        SwiGluBackwardResult<TStorage> swigluBwd1 = SwiGluKernel.Backward(first, second, upstream, maximumDegree: 1);
        SwiGluBackwardResult<TStorage> swigluBwd16 = SwiGluKernel.Backward(first, second, upstream, maximumDegree: 16);
        FloatTensor<TStorage> silu1 = SiluKernel.Forward(second, maximumDegree: 1);
        FloatTensor<TStorage> silu16 = SiluKernel.Forward(second, maximumDegree: 16);
        FloatTensor<TStorage> siluBwd1 = SiluKernel.Backward(second, upstream, maximumDegree: 1);
        FloatTensor<TStorage> siluBwd16 = SiluKernel.Backward(second, upstream, maximumDegree: 16);
        FloatTensor<TStorage> residual1 = ResidualKernel.Forward(first, second, maximumDegree: 1);
        FloatTensor<TStorage> residual16 = ResidualKernel.Forward(first, second, maximumDegree: 16);
        SoftmaxCrossEntropyForwardResult ce1 = SoftmaxCrossEntropyKernel.Forward(first, classIndex, maximumDegree: 1);
        SoftmaxCrossEntropyForwardResult ce16 = SoftmaxCrossEntropyKernel.Forward(first, classIndex, maximumDegree: 16);
        FloatTensor<TStorage> ceBwd1 = SoftmaxCrossEntropyKernel.Backward<TStorage>(
            ce1.SoftmaxProbability,
            classIndex,
            lossGradient,
            maximumDegree: 1
        );
        FloatTensor<TStorage> ceBwd16 = SoftmaxCrossEntropyKernel.Backward<TStorage>(
            ce16.SoftmaxProbability,
            classIndex,
            lossGradient,
            maximumDegree: 16
        );
        FloatTensor<TStorage> mseBwd1 = MeanSquaredErrorKernel.Backward(first, second, lossGradient, maximumDegree: 1);
        FloatTensor<TStorage> mseBwd16 = MeanSquaredErrorKernel.Backward(
            first,
            second,
            lossGradient,
            maximumDegree: 16
        );

        // Then: Every output, cache, loss, and gradient buffer matches byte-for-byte.
        AssertBytesEqual(rms1.Normalized.Values, rms16.Normalized.Values);
        AssertBytesEqual(rms1.MeanSquare.Values, rms16.MeanSquare.Values);
        AssertBytesEqual(rms1.InverseRootMeanSquare.Values, rms16.InverseRootMeanSquare.Values);
        AssertBytesEqual(rmsBwd1.InputGradient.Values, rmsBwd16.InputGradient.Values);
        AssertBytesEqual(rmsBwd1.NormalizationScaleGradient.Values, rmsBwd16.NormalizationScaleGradient.Values);
        AssertBytesEqual(swiglu1.Values, swiglu16.Values);
        AssertBytesEqual(swigluBwd1.UpProjectionGradient.Values, swigluBwd16.UpProjectionGradient.Values);
        AssertBytesEqual(swigluBwd1.GateGradient.Values, swigluBwd16.GateGradient.Values);
        AssertBytesEqual(silu1.Values, silu16.Values);
        AssertBytesEqual(siluBwd1.Values, siluBwd16.Values);
        AssertBytesEqual(residual1.Values, residual16.Values);
        AssertBytesEqual(ce1.Loss.Values, ce16.Loss.Values);
        AssertBytesEqual(ce1.SoftmaxProbability.Values, ce16.SoftmaxProbability.Values);
        AssertBytesEqual(ceBwd1.Values, ceBwd16.Values);
        AssertBytesEqual(mseBwd1.Values, mseBwd16.Values);
    }

    private static UInt32Tensor CreateClassLabels()
    {
        uint[] labels = new uint[BatchSize];
        for (int row = 0; row < BatchSize; row++)
        {
            labels[row] = checked((uint)((row * 13 + 5) % Width));
        }
        return UInt32Tensor.BorrowOwnedStorage(
            labels,
            new TensorShape([BatchSize]),
            StorageIdentity.ForOwner(labels),
            "Byte-identity labels"
        );
    }

    private static FloatTensor<TStorage> CreateTensor<TStorage>(TensorShape shape, int seed)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int count = checked((int)shape.ElementCount);
        TStorage[] values = new TStorage[count];
        for (int index = 0; index < count; index++)
        {
            float raw = (((index * seed + 7) % 41) - 20) * 0.0625F;
            values[index] = TStorage.CreateChecked(raw);
        }
        return FloatTensor<TStorage>.Create(values, shape);
    }

    private static void AssertBytesEqual<TStorage>(ReadOnlySpan<TStorage> expected, ReadOnlySpan<TStorage> actual)
        where TStorage : unmanaged
    {
        Assert.True(MemoryMarshal.AsBytes(expected).SequenceEqual(MemoryMarshal.AsBytes(actual)));
    }
}
