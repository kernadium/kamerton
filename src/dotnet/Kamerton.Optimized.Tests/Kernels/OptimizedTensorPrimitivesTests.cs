using System;
using Kamerton.Optimized.Kernels.Simd;
using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>
/// Verifies bit-for-bit IEEE-754 binary32 equivalence for every exact float element-wise kernel
/// backed by System.Numerics.Tensors.TensorPrimitives.
/// </summary>
public sealed class OptimizedTensorPrimitivesTests
{
    private static readonly int[] ElementWidths = [1, 15, 16, 17, 37, 1027];
    private static readonly int[] Q8BlockWidths = [1, 17, 64];

    /// <summary>Verifies TensorPrimitives softmax Normalize matches scalar division bit-for-bit.</summary>
    [Fact]
    public void ShouldMatchScalarDivisionBitForBitWhenSoftmaxNormalizeRuns()
    {
        // Given: Positive, zero, and subnormal exponentials across scalar-only, vector-exact, and tail widths.
        const float Denominator = 3.1415927F;

        foreach (int length in ElementWidths)
        {
            float[] exponentials = CreatePositiveValues(length);
            exponentials[0] = 0.0F;
            if (length > 1)
            {
                exponentials[^1] = BitConverter.UInt32BitsToSingle(0x0040_0000);
            }

            float[] expected = new float[length];
            for (int index = 0; index < length; index++)
            {
                expected[index] = exponentials[index] / Denominator;
            }

            float[] actual = new float[length];

            // When: SimdSoftmaxExecution.Normalize delegates to TensorPrimitives.Divide.
            SimdSoftmaxExecution.Normalize(exponentials, Denominator, actual);

            // Then: Every probability word is bit-for-bit identical to scalar binary32 division.
            Assert.Equal(ToBits(expected), ToBits(actual));
        }
    }

    /// <summary>Verifies TensorPrimitives softmax CrossEntropyGradient matches scalar ops bit-for-bit.</summary>
    [Fact]
    public void ShouldMatchScalarCrossEntropyGradientBitForBitWhenFloatRouteRuns()
    {
        // Given: Probability rows with a non-power-of-two batch divisor and signed upstream gradient.
        const float BatchDivisor = 7.0F;
        const float UpstreamGradient = -0.375F;

        foreach (int length in ElementWidths)
        {
            float[] probabilities = CreatePositiveValues(length);
            int selectedClass = length / 2;
            float[] expected = new float[length];
            for (int index = 0; index < length; index++)
            {
                float difference = probabilities[index] - (index == selectedClass ? 1.0F : 0.0F);
                expected[index] = difference / BatchDivisor * UpstreamGradient;
            }

            float[] actual = new float[length];

            // When: SimdSoftmaxExecution.CrossEntropyGradient runs on float storage.
            SimdSoftmaxExecution.CrossEntropyGradient<float>(
                probabilities,
                selectedClass,
                BatchDivisor,
                UpstreamGradient,
                actual
            );

            // Then: Every gradient element word is bit-for-bit identical to scalar binary32 evaluation.
            Assert.Equal(ToBits(expected), ToBits(actual));
        }
    }

    /// <summary>Verifies TensorPrimitives SimdExecution.Add matches scalar addition bit-for-bit.</summary>
    [Fact]
    public void ShouldMatchScalarAdditionBitForBitWhenFloatAddRuns()
    {
        // Given: Signed, negative-zero, and mixed-width float operands.
        foreach (int length in ElementWidths)
        {
            float[] left = CreateSignedValues(length, seed: 3);
            float[] right = CreateSignedValues(length, seed: 11);
            left[0] = -0.0F;
            right[0] = -0.0F;
            float[] expected = new float[length];
            for (int index = 0; index < length; index++)
            {
                expected[index] = left[index] + right[index];
            }

            float[] actual = new float[length];

            // When: SimdExecution.Add<float> delegates to TensorPrimitives.Add.
            int executedVectors = SimdExecution.Add<float>(left, right, actual);

            // Then: Every sum word (including -0.0F) and reported vector-element count match exactly.
            Assert.Equal(length - (length % SimdExecution.LaneCount), executedVectors);
            Assert.Equal(ToBits(expected), ToBits(actual));
        }
    }

    /// <summary>Verifies TensorPrimitives MeanSquaredErrorGradient matches scalar ops bit-for-bit.</summary>
    [Fact]
    public void ShouldMatchScalarMseGradientBitForBitWhenFloatRouteRuns()
    {
        // Given: Prediction and target float spans with a non-unit upstream scalar across lane boundaries.
        const float UpstreamGradient = 0.625F;

        foreach (int length in ElementWidths)
        {
            float[] prediction = CreateSignedValues(length, seed: 5);
            float[] target = CreateSignedValues(length, seed: 13);
            float[] expected = new float[length];
            for (int index = 0; index < length; index++)
            {
                float difference = prediction[index] - target[index];
                expected[index] = 2.0F * difference / length * UpstreamGradient;
            }

            float[] actual = new float[length];

            // When: SimdExecution.MeanSquaredErrorGradient<float> runs via TensorPrimitives.
            SimdExecution.MeanSquaredErrorGradient<float>(prediction, target, UpstreamGradient, actual);

            // Then: Every output gradient word is bit-for-bit identical to the exact scalar order.
            Assert.Equal(ToBits(expected), ToBits(actual));
        }
    }

    /// <summary>Verifies TensorPrimitives RMSNorm NormalizeRow matches scalar multiplications bit-for-bit.</summary>
    [Fact]
    public void ShouldMatchScalarRmsNormRowBitForBitWhenFloatRouteRuns()
    {
        // Given: Two-row residual streams and scale weights over finite signed values.
        const int BatchSize = 2;

        foreach (int width in ElementWidths)
        {
            float[] residual = CreateSignedValues(BatchSize * width, seed: 7);
            float[] scale = CreateSignedValues(width, seed: 19);
            float[] normalized = new float[BatchSize * width];
            float[] meanSquare = new float[BatchSize];
            float[] inverse = new float[BatchSize];

            // When: SimdRmsNormExecution.Forward<float> evaluates statistics and TensorPrimitives NormalizeRow.
            SimdRmsNormExecution.Forward<float>(
                residual,
                BatchSize,
                width,
                scale,
                1.0E-5F,
                normalized,
                meanSquare,
                inverse
            );

            // Then: Every normalized word equals (residual[i] * inverse) * scale[i] bit-for-bit.
            float[] expected = new float[BatchSize * width];
            for (int batch = 0; batch < BatchSize; batch++)
            {
                int offset = batch * width;
                for (int col = 0; col < width; col++)
                {
                    expected[offset + col] = (residual[offset + col] * inverse[batch]) * scale[col];
                }
            }

            Assert.Equal(ToBits(expected), ToBits(normalized));
        }
    }

    /// <summary>Verifies TensorPrimitives Q8 NormalizeBlock matches scalar division and coding bit-for-bit.</summary>
    [Fact]
    public void ShouldMatchScalarQ8EncodingBitForBitWhenNormalizeBlockRuns()
    {
        // Given: Finite signed first-moment blocks including -0.0F across tail and full block widths.
        foreach (int length in Q8BlockWidths)
        {
            float[] logical = CreateSignedValues(length, seed: 23);
            logical[0] = -0.0F;
            byte[] actualCodes = new byte[length];

            // When: OptimizerQ8MomentCodec encodes the block via TensorPrimitives.Divide NormalizeBlock.
            float actualScale = OptimizerQ8MomentCodec.EncodeBlock(OptimizerMomentKind.First, logical, actualCodes);

            // Then: Scale and every quantized code match scalar division followed by nearest codebook lookup.
            float expectedScale = 0.0F;
            for (int index = 0; index < length; index++)
            {
                expectedScale = MathF.Max(expectedScale, MathF.Abs(logical[index]));
            }

            Assert.Equal(BitConverter.SingleToUInt32Bits(expectedScale), BitConverter.SingleToUInt32Bits(actualScale));
            byte[] expectedCodes = new byte[length];
            for (int index = 0; index < length; index++)
            {
                float normalized = expectedScale == 0.0F ? 0.0F : logical[index] / expectedScale;
                expectedCodes[index] = OptimizerQ8MomentCodec.FindNearestCode(normalized, OptimizerMomentKind.First);
            }

            Assert.Equal(expectedCodes, actualCodes);
        }
    }

    private static float[] CreatePositiveValues(int count)
    {
        float[] values = new float[count];
        for (int index = 0; index < count; index++)
        {
            values[index] = (((index * 19) % 53) + 1) / 37.0F;
        }

        return values;
    }

    private static float[] CreateSignedValues(int count, int seed)
    {
        float[] values = new float[count];
        for (int index = 0; index < count; index++)
        {
            values[index] = ((((index * 29) + (seed * 13)) % 83) - 41) / 29.0F;
        }

        return values;
    }

    private static uint[] ToBits(float[] values)
    {
        return Array.ConvertAll(values, BitConverter.SingleToUInt32Bits);
    }
}
