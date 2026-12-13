using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Tests.BFloat16Route;

/// <summary>Verifies typed stores and mixed-precision gradients through dotnet_optimized block operations.</summary>
public sealed class BFloat16KernelCompositionTests
{
    /// <summary>Verifies normalization keeps its statistics and gain gradients in fp32.</summary>
    [Theory]
    [InlineData(0, Label = "scalar")]
    [InlineData(1, Label = "vector_and_tail")]
    [InlineData(2, Label = "two_vectors_and_tail")]
    public void ShouldKeepStatisticsAndGainGradientsWhenBFloat16NormalizationRuns(int vectorCount)
    {
        // Given: Exact unit residuals and an upstream value whose gain gradient needs fp32.
        int width = (vectorCount * SimdExecution.LaneCount) + 1;
        FloatTensor<BFloat16> residual = Filled(0x3F80, width);
        FloatTensor<BFloat16> scale = FloatTensor<BFloat16>.Create(
            residual.Values,
            new TensorShape([checked((ulong)width)])
        );
        FloatTensor<BFloat16> upstream = Filled(0x3F82, width);

        // When: Forward caches fp32 statistics and backward consumes those exact values.
        RmsNormForwardResult<BFloat16> forward = RmsNormKernel.Forward(residual, scale, 8.0);
        RmsNormBackwardResult<BFloat16> backward = RmsNormKernel.Backward(
            residual,
            scale,
            forward.InverseRootMeanSquare,
            upstream
        );

        // Then: Only activation stores round; the gain gradient retains its non-bf16 value.
        float inverse = 1.0F / 3.0F;
        float gainGradient = 1.015625F * inverse;
        float projected = inverse * inverse;
        projected *= inverse;
        projected *= 1.015625F;
        Assert.Equal(1.0F, forward.MeanSquare.Values[0]);
        Assert.Equal(inverse, forward.InverseRootMeanSquare.Values[0]);
        Assert.All(forward.Normalized.Values.ToArray(), value => Assert.Equal(Round(inverse), value));
        Assert.All(backward.InputGradient.Values.ToArray(), value =>
            Assert.Equal(Round(gainGradient - projected), value)
        );
        Assert.All(backward.NormalizationScaleGradient.Values.ToArray(), value => Assert.Equal(gainGradient, value));
        Assert.NotEqual(gainGradient, float.CreateChecked(Round(gainGradient)));
        Assert.Equal(
            ElementDType.Binary32,
            TensorViewBinding.Create(backward.NormalizationScaleGradient).Descriptor.ElementDType
        );
    }

    /// <summary>Verifies both cached statistics preserve values that bf16 would change.</summary>
    [Fact]
    public void ShouldKeepNativeStatisticsWhenBFloat16InputsNeedMorePrecision()
    {
        // Given: Exact bf16 inputs whose mean-square and inverse are not bf16-exact.
        FloatTensor<BFloat16> residual = FloatTensor<BFloat16>.Create(
            [Round(1.0078125F), Round(1F)],
            new TensorShape([1, 2])
        );
        FloatTensor<BFloat16> scale = FloatTensor<BFloat16>.Create([Round(1F), Round(1F)], new TensorShape([2]));
        float expectedMeanSquare = ((1.0078125F * 1.0078125F) + 1F) / 2F;
        float expectedInverse = 1F / MathF.Sqrt(expectedMeanSquare + 0.25F);

        // When: The ordinary bf16 kernel retains its forward statistics.
        RmsNormForwardResult<BFloat16> result = RmsNormKernel.Forward(residual, scale, 0.25);

        // Then: Only the activation is bf16; neither stored statistic has an early bf16 round.
        Assert.Equal(ElementDType.BFloat16, TensorViewBinding.Create(result.Normalized).Descriptor.ElementDType);
        Assert.Equal(ElementDType.Binary32, TensorViewBinding.Create(result.MeanSquare).Descriptor.ElementDType);
        Assert.Equal(
            ElementDType.Binary32,
            TensorViewBinding.Create(result.InverseRootMeanSquare).Descriptor.ElementDType
        );
        Assert.Equal(expectedMeanSquare, result.MeanSquare.Values[0]);
        Assert.Equal(expectedInverse, result.InverseRootMeanSquare.Values[0]);
        Assert.NotEqual(expectedMeanSquare, float.CreateChecked(Round(expectedMeanSquare)));
        Assert.NotEqual(expectedInverse, float.CreateChecked(Round(expectedInverse)));
    }

    /// <summary>Verifies the graph gate equation does not inherit an extra stored product.</summary>
    [Theory]
    [InlineData(0, Label = "scalar")]
    [InlineData(1, Label = "vector_and_tail")]
    public void ShouldRoundOnlyFinalGateGradientWhenSwiGluBackwardIsComposed(int vectorCount)
    {
        // Given: A gate/product triple whose extra intermediate rounding changes one bf16 code.
        int width = (vectorCount * SimdExecution.LaneCount) + 1;
        FloatTensor<BFloat16> gate = Filled(0x3E80, width);
        FloatTensor<BFloat16> up = Filled(0x3F01, width);
        FloatTensor<BFloat16> upstream = Filled(0x3F0E, width);

        // When: The direct graph equation evaluates before the single declared gradient store.
        SwiGluBackwardResult<BFloat16> direct = SwiGluKernel.Backward(up, gate, upstream);
        FloatTensor<BFloat16> storedProduct = Filled(
            BitConverter.BFloat16ToUInt16Bits(Round(0.50390625F * 0.5546875F)),
            width
        );
        FloatTensor<BFloat16> doubleRounded = SiluKernel.Backward(gate, storedProduct);

        // Then: The direct result is 0x3e33; the tempting standalone-leaf composition is 0x3e32.
        Assert.All(direct.GateGradient.Values.ToArray(), value =>
            Assert.Equal((ushort)0x3E33, BitConverter.BFloat16ToUInt16Bits(value))
        );
        Assert.All(doubleRounded.Values.ToArray(), value =>
            Assert.Equal((ushort)0x3E32, BitConverter.BFloat16ToUInt16Bits(value))
        );
    }

    /// <summary>Verifies compound SwiGLU and standalone SiLU both preserve signed zero.</summary>
    [Fact]
    public void ShouldPreserveSignedZeroAndRawGateWhenBFloat16ElementwiseChainRuns()
    {
        // Given: Negative-zero and negative gates, with a width spanning the vector tail.
        int width = SimdExecution.LaneCount + 1;
        BFloat16[] gates = Filled(0xBF80, width).Values.ToArray();
        gates[0] = BitConverter.UInt16BitsToBFloat16(0x8000);
        FloatTensor<BFloat16> gate = FloatTensor<BFloat16>.Create(gates, Filled(0, width).Shape);
        FloatTensor<BFloat16> up = Filled(0x4000, width);

        // When: SwiGLU consumes raw gates, independently of the standalone SiLU output.
        FloatTensor<BFloat16> silu = SiluKernel.Forward(gate);
        FloatTensor<BFloat16> product = SwiGluKernel.Forward(up, gate);
        FloatTensor<BFloat16> residual = ResidualKernel.Forward(Filled(0x3F80, width), product);
        ResidualBackwardResult<BFloat16> reverse = ResidualKernel.Backward(residual);

        // Then: Signed zero survives SiLU, and identity-edge gradients own separate storage.
        Assert.Equal((ushort)0x8000, BitConverter.BFloat16ToUInt16Bits(silu.Values[0]));
        Assert.Equal((ushort)0x8000, BitConverter.BFloat16ToUInt16Bits(product.Values[0]));
        Assert.Equal(1.0F, float.CreateChecked(residual.Values[0]));
        for (int index = 1; index < width; index++)
        {
            Assert.Equal(Round(-2.0F / (1.0F + MathF.Exp(1.0F))), product.Values[index]);
            Assert.Equal(Round(1.0F + float.CreateChecked(product.Values[index])), residual.Values[index]);
        }

        Assert.NotSame(residual.StorageIdentity, reverse.ResidualStreamGradient.StorageIdentity);
        Assert.NotSame(reverse.ResidualStreamGradient.StorageIdentity, reverse.DownProjectionGradient.StorageIdentity);
        Assert.Equal(residual.Values.ToArray(), reverse.DownProjectionGradient.Values.ToArray());
    }

    /// <summary>Verifies loss evaluation and its scalar upstream retain fp32 independently of predictions.</summary>
    [Theory]
    [InlineData(0, Label = "scalar")]
    [InlineData(1, Label = "vector_and_tail")]
    public void ShouldKeepLossInFloat32WhenBFloat16PredictionIsDifferentiated(int vectorCount)
    {
        // Given: A bf16 prediction whose square is not itself representable in bf16.
        int width = (vectorCount * SimdExecution.LaneCount) + 1;
        FloatTensor<BFloat16> prediction = Filled(0x3F81, width);
        FloatTensor<BFloat16> target = Filled(0, width);

        // When: MSE forward and backward use a nonunit fp32 scalar upstream.
        FloatTensor loss = MeanSquaredErrorKernel.Forward(prediction, target);
        FloatTensor<BFloat16> gradient = MeanSquaredErrorKernel.Backward(prediction, target, FloatTensor.Scalar(0.75F));

        // Then: The loss retains the fp32 product while each activation gradient has one bf16 store.
        Assert.Equal(1.01568603515625F, loss.Values[0]);
        float expectedGradient = 2.0F * 1.0078125F / width * 0.75F;
        Assert.All(gradient.Values.ToArray(), value => Assert.Equal(Round(expectedGradient), value));
    }

    /// <summary>Verifies CE retains fp32 probabilities until the declared logits-gradient store.</summary>
    [Theory]
    [InlineData(0, Label = "scalar")]
    [InlineData(1, Label = "vector_and_tail")]
    public void ShouldUseFloat32ProbabilityWhenBFloat16CrossEntropyRuns(int vectorCount)
    {
        // Given: Uniform bf16 logits with a selected tail class and nonunit scalar upstream.
        int width = (vectorCount * SimdExecution.LaneCount) + 3;
        FloatTensor<BFloat16> logits = Filled(0x42C8, width);
        uint[] labels = [checked((uint)(width - 1))];
        UInt32Tensor classes = UInt32Tensor.BorrowOwnedStorage(
            labels,
            new TensorShape([1]),
            StorageIdentity.ForOwner(labels),
            "CE labels"
        );

        // When: Forward retains probabilities and backward rounds only its final gradient.
        SoftmaxCrossEntropyForwardResult forward = SoftmaxCrossEntropyKernel.Forward(logits, classes);
        FloatTensor<BFloat16> gradient = SoftmaxCrossEntropyKernel.Backward<BFloat16>(
            forward.SoftmaxProbability,
            classes,
            FloatTensor.Scalar(0.75F)
        );

        // Then: The full-precision probability and loss are not prematurely reduced to bf16.
        float probability = 1.0F / width;
        Assert.Equal(
            ElementDType.Binary32,
            TensorViewBinding.Create(forward.SoftmaxProbability).Descriptor.ElementDType
        );
        Assert.NotEqual(probability, float.CreateChecked(Round(probability)));
        Assert.Equal(MathF.Log(width), forward.Loss.Values[0]);
        Assert.All(forward.SoftmaxProbability.Values.ToArray(), value => Assert.Equal(probability, value));
        for (int index = 0; index < width; index++)
        {
            Assert.Equal(Round((probability - (index == width - 1 ? 1.0F : 0.0F)) * 0.75F), gradient.Values[index]);
        }
    }

    /// <summary>Verifies selected-class adjustment precedes the only final gradient store.</summary>
    [Theory]
    [InlineData(0, Label = "scalar")]
    [InlineData(1, Label = "vector_and_tail")]
    public void ShouldNotRoundUnadjustedProbabilityWhenSelectedGradientIsZero(int vectorCount)
    {
        // Given: Probability one at the selected class, with an upstream beyond finite bf16.
        int width = (vectorCount * SimdExecution.LaneCount) + 1;
        float[] probabilities = new float[width];
        probabilities[0] = 1.0F;
        BFloat16[] gradient = new BFloat16[width];

        // When: CE forms (p-onehot) before multiplying and writing the declared bf16 gradient.
        SimdSoftmaxExecution.CrossEntropyGradient<BFloat16>(probabilities, 0, 1.0F, float.MaxValue, gradient);

        // Then: All final values are zero; a throw here would be from an undeclared temporary store.
        Assert.All(gradient, value => Assert.Equal((ushort)0, BitConverter.BFloat16ToUInt16Bits(value)));
    }

    /// <summary>Verifies finite fp32 arithmetic may still fail a declared bf16 activation store.</summary>
    [Fact]
    public void ShouldRefuseWhenBFloat16ResidualStoreRoundsToInfinity()
    {
        // Given: Max bf16 plus exactly half its final rounding interval, both finite operands.
        FloatTensor<BFloat16> residual = Filled(0x7F7F, SimdExecution.LaneCount + 1);
        FloatTensor<BFloat16> delta = Filled(0x7B00, SimdExecution.LaneCount + 1);
        BFloat16[] before = residual.Values.ToArray();

        // When: The sum is finite in fp32 but its bf16 round-to-even result would be infinity.
        KernelException error = Assert.Throws<KernelException>(() => ResidualKernel.Forward(residual, delta));

        // Then: No output is published and the caller's retained operand is unchanged.
        Assert.Equal(KernelException.NonFinite, error.Code);
        Assert.Equal(before, residual.Values.ToArray());
    }

    /// <summary>Creates native bf16 matrix storage directly from an exact word.</summary>
    private static FloatTensor<BFloat16> Filled(ushort bits, int width)
    {
        BFloat16[] values = new BFloat16[width];
        Array.Fill(values, BitConverter.UInt16BitsToBFloat16(bits));
        return FloatTensor<BFloat16>.Create(values, new TensorShape([1, checked((ulong)width)]));
    }

    /// <summary>Uses the separately tested family conversion for expected declared stores.</summary>
    private static BFloat16 Round(float value)
    {
        return Kamerton.DataTypes.DataTypeOperations.ConvertScalarToBFloat16(value);
    }
}
