using System;
using System.Numerics;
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
using RmsNormBackwardResult = Kamerton.Optimized.Kernels.RmsNormBackwardResult<float>;
using RmsNormForwardCache = Kamerton.Optimized.Kernels.KernelSet.RmsNormForwardCache<float>;

namespace Kamerton.Optimized.Tests.Kernels.Structured;

/// <summary>Verifies vector bodies and scalar tails in dotnet_optimized structured kernels.</summary>
public sealed class StructuredKernelVectorizationTests
{
    /// <summary>Verifies affine evaluation retains the dot product until its single output store.</summary>
    [Theory]
    [InlineData(
        new ushort[] { 0x3F80, 0x3F81 },
        new ushort[] { 0x3F80, 0x3F80 },
        0x3C00,
        0x4001,
        0x4000,
        Label = "dot_midpoint"
    )]
    [InlineData(
        new ushort[] { 0x3E07 },
        new ushort[] { 0x3E4D },
        0x3E8F,
        0x3E9D,
        0x3E9C,
        Label = "dotnet_educational_single_store"
    )]
    public void ShouldRoundOnlyFinalOutputWhenBFloat16BiasIsAdded(
        ushort[] inputBits,
        ushort[] weightBits,
        int biasBits,
        int expectedBits,
        int twoStoreBits
    )
    {
        // Given: A halfway matrix result whose rounding changes the subsequent biased result.
        BFloat16[] input = Array.ConvertAll(inputBits, BitConverter.UInt16BitsToBFloat16);
        BFloat16[] weight = Array.ConvertAll(weightBits, BitConverter.UInt16BitsToBFloat16);
        BFloat16[] bias = [BitConverter.UInt16BitsToBFloat16(checked((ushort)biasBits))];
        BFloat16[] output = new BFloat16[1];

        // When: Projection and bias execute together without an intermediate tensor allocation.
        SimdProjectionExecution.ProjectWithBias<BFloat16>(input, 1, input.Length, weight, 1, bias, output);

        // Then: The exact dot plus bias stores once, unlike rounding the projection before adding bias.
        Assert.Equal(checked((ushort)expectedBits), BitConverter.BFloat16ToUInt16Bits(output[0]));
        Assert.NotEqual(checked((ushort)twoStoreBits), BitConverter.BFloat16ToUInt16Bits(output[0]));
    }

    /// <summary>Verifies bf16 forward and input gradients retain fp32 parameter-gradient precision.</summary>
    [Theory]
    [InlineData(0, Label = "scalar")]
    [InlineData(1, Label = "one_vector_and_tail")]
    [InlineData(2, Label = "two_vectors_and_tail")]
    public void ShouldKeepMixedGradientStorageWhenBFloat16ProjectionRuns(int vectorCount)
    {
        // Given: Native bf16 operands with a product that is not representable in bf16.
        int width = (vectorCount * SimdExecution.LaneCount) + 1;
        BFloat16[] inputValues = new BFloat16[width];
        BFloat16[] weightValues = new BFloat16[width];
        BFloat16 inputValue = BitConverter.UInt16BitsToBFloat16(0x3F81);
        Array.Fill(inputValues, inputValue);
        Array.Fill(weightValues, BitConverter.UInt16BitsToBFloat16(0x3F00));
        FloatTensor<BFloat16> input = FloatTensor<BFloat16>.Create(
            inputValues,
            new TensorShape([1, checked((ulong)width)])
        );
        FloatTensor<BFloat16> weight = FloatTensor<BFloat16>.Create(weightValues, input.Shape);
        FloatTensor<BFloat16> upstream = FloatTensor<BFloat16>.Create([inputValue], new TensorShape([1, 1]));

        // When: Forward, input-gradient GEMM and weight-gradient accumulation use this route.
        FloatTensor<BFloat16> forward = ProjectionKernel.Forward(input, weight);
        ProjectionBackwardResult<BFloat16> backward = ProjectionKernel.Backward(input, weight, upstream);

        // Then: Activations round to bf16, but the exact fp32 weight-gradient product is not narrowed.
        BFloat16 expectedForward = Kamerton.DataTypes.DataTypeOperations.ConvertScalarToBFloat16(width * 0.50390625);
        Assert.Equal(expectedForward, forward.Values[0]);
        Assert.All(backward.InputGradient.Values.ToArray(), value =>
            Assert.Equal((ushort)0x3F01, BitConverter.BFloat16ToUInt16Bits(value))
        );
        Assert.All(backward.WeightGradient.Values.ToArray(), value => Assert.Equal(1.01568603515625F, value));
        Assert.Equal(ElementDType.BFloat16, TensorViewBinding.Create(backward.InputGradient).Descriptor.ElementDType);
        Assert.Equal(ElementDType.Binary32, TensorViewBinding.Create(backward.WeightGradient).Descriptor.ElementDType);
    }

    /// <summary>Verifies vector widening does not discard bf16 sign or low exponent bits.</summary>
    [Fact]
    public void ShouldPreserveStoredWordsWhenBFloat16MatrixUsesVectorColumns()
    {
        // Given: Two bf16 matrix rows with alternating signed, exactly representable values.
        int width = (2 * SimdExecution.LaneCount) + 1;
        BFloat16[] rightValues = new BFloat16[2 * width];
        for (int index = 0; index < width; index++)
        {
            rightValues[index] = BitConverter.UInt16BitsToBFloat16((ushort)(index % 2 == 0 ? 0x3F81 : 0xBF81));
            rightValues[width + index] = BitConverter.UInt16BitsToBFloat16(0x3F00);
        }

        FloatTensor<BFloat16> left = FloatTensor<BFloat16>.Create(
            [BitConverter.UInt16BitsToBFloat16(0x3F80), BitConverter.UInt16BitsToBFloat16(0x4000)],
            new TensorShape([1, 2])
        );
        FloatTensor<BFloat16> right = FloatTensor<BFloat16>.Create(
            rightValues,
            new TensorShape([2, checked((ulong)width)])
        );

        // When: The shared-dimension accumulation reaches vector bodies and the final scalar.
        FloatTensor<BFloat16> result = MatrixKernel.Multiply(left, right);

        // Then: Every column has its expected single bf16 RNE store, including the halfway case.
        for (int index = 0; index < width; index++)
        {
            ushort expected = (ushort)(index % 2 == 0 ? 0x4000 : 0xBC00);
            Assert.Equal(expected, BitConverter.BFloat16ToUInt16Bits(result.Values[index]));
        }
    }

    /// <summary>Verifies matrix output-column vector tiles and their scalar tail.</summary>
    [Fact]
    public void ShouldComputeExpectedTailWhenMatrixWidthExceedsOneVector()
    {
        // Given: One output row with one complete SIMD tile and one tail column.
        int outputWidth = SimdExecution.LaneCount + 1;
        float[] right = new float[checked(2 * outputWidth)];
        float[] expected = new float[outputWidth];
        for (int column = 0; column < outputWidth; column++)
        {
            right[column] = column;
            right[outputWidth + column] = 1;
            expected[column] = (2 * column) + 3;
        }

        // When: Row-major matrix multiplication evaluates vector and tail columns.
        KernelExecution<FloatTensor> result = CreateKernelSet()
            .MatrixMultiplication(
                ContiguousView([2, 3], [1, 2]),
                ContiguousView(right, [2, checked((ulong)outputWidth)]),
                Scope()
            );

        // Then: Every column preserves ascending shared-dimension accumulation.
        Assert.Equal(expected, result.Value.Values.ToArray());
    }

    /// <summary>Verifies dense dot and gradient paths span a vector body and scalar tail.</summary>
    [Fact]
    public void ShouldComputeExpectedTailWhenDenseInputWidthExceedsOneVector()
    {
        // Given: Unit input and weight rows one element wider than the resolved SIMD width.
        int inputWidth = SimdExecution.LaneCount + 1;
        float[] input = new float[inputWidth];
        float[] weight = new float[inputWidth];
        Array.Fill(input, 1.0F);
        Array.Fill(weight, 1.0F);
        OptimizedKernelSet kernels = CreateKernelSet();
        KernelExecutionScope scope = Scope();
        KernelForwardExecution<FloatTensor, DenseForwardCache> forward = kernels.DenseForward(
            ContiguousView(input, [1, checked((ulong)inputWidth)]),
            ContiguousView(weight, [1, checked((ulong)inputWidth)]),
            ContiguousView([0], [1]),
            scope
        );

        // When: Backward evaluates matrix and outer-product vector paths.
        KernelExecution<DenseBackwardResult> backward = kernels.DenseBackward(
            forward.Cache,
            ContiguousView([2], [1, 1]),
            scope
        );

        // Then: Dot, input-gradient, and weight-gradient tails are all present and exact.
        Assert.Equal(inputWidth, forward.Value.Values[0]);
        Assert.All(backward.Value.InputGradient.Values.ToArray(), value => Assert.Equal(2.0F, value));
        Assert.All(backward.Value.WeightGradient.Values.ToArray(), value => Assert.Equal(2.0F, value));
        Assert.Equal(2.0F, backward.Value.BiasGradient.Values[0]);
    }

    /// <summary>Verifies RMSNorm vector statistics and gradients include the scalar tail.</summary>
    [Fact]
    public void ShouldComputeExpectedTailWhenRmsNormWidthExceedsOneVector()
    {
        // Given: Unit residual, scale, and gradient rows one element wider than one SIMD vector.
        int width = SimdExecution.LaneCount + 1;
        float[] values = new float[width];
        Array.Fill(values, 1.0F);
        OptimizedKernelSet kernels = CreateKernelSet();
        KernelExecutionScope scope = Scope();
        KernelForwardExecution<FloatTensor, RmsNormForwardCache> forward = kernels.RmsNormForward(
            ContiguousView(values, [1, checked((ulong)width)]),
            ContiguousView(values, [checked((ulong)width)]),
            3.0,
            scope
        );

        // When: Backward evaluates both horizontal and batch-accumulation routes.
        KernelExecution<RmsNormBackwardResult> backward = kernels.RmsNormBackward(
            forward.Cache,
            ContiguousView(values, [1, checked((ulong)width)]),
            scope
        );

        // Then: Vector-body and tail results agree for every element.
        Assert.All(forward.Value.Values.ToArray(), value => Assert.Equal(0.5F, value));
        Assert.All(backward.Value.InputGradient.Values.ToArray(), value => Assert.Equal(0.375F, value));
        Assert.All(backward.Value.NormalizationScaleGradient.Values.ToArray(), value => Assert.Equal(0.5F, value));
    }
}
