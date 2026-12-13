using System;
using System.Collections.Generic;
using System.Runtime.Intrinsics;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Lane reductions from registers keep the exact order of a loop over the lanes.</summary>
public sealed class SimdLaneReductionTests
{
    private const int RandomVectors = 2000;

    /// <summary>Verifies the register sum equals the lane-order loop bit for bit on random and special lanes.</summary>
    [Theory]
    [InlineData(4, Label = "128-bit-registers")]
    [InlineData(8, Label = "256-bit-registers")]
    [InlineData(16, Label = "512-bit-registers")]
    public void ShouldAddLanesInLaneOrderWhenValuesAreRandomOrSpecial(int width)
    {
        // Given: random magnitudes and signs, signed zeros, infinities and NaN in every lane position,
        // and both zero seeds.
        foreach (float[] lanes in Cases(width))
        {
            foreach (float seed in new[] { 0.0F, -0.0F })
            {
                // When: the register reduction and the reference loop add the same lanes.
                float expected = LoopSum(seed, lanes);
                float actual = RegisterSum(seed, lanes);

                // Then: the results are the same bits (NaN payloads included).
                Assert.Equal(BitConverter.SingleToInt32Bits(expected), BitConverter.SingleToInt32Bits(actual));
            }
        }
    }

    /// <summary>Verifies the register maximum equals the lane-order MathF.Max loop bit for bit.</summary>
    [Theory]
    [InlineData(4, Label = "128-bit-registers")]
    [InlineData(8, Label = "256-bit-registers")]
    [InlineData(16, Label = "512-bit-registers")]
    public void ShouldTakeMaximumInLaneOrderWhenValuesAreRandomOrSpecial(int width)
    {
        // Given: the same random and special lanes.
        foreach (float[] lanes in Cases(width))
        {
            // When: the register maximum and the reference loop compare the same lanes.
            float expected = lanes[0];
            for (int lane = 1; lane < lanes.Length; lane++)
            {
                expected = MathF.Max(expected, lanes[lane]);
            }
            float actual = width switch
            {
                4 => SimdFloatVector.MaxLanesInOrder(Vector128.Create<float>(lanes)),
                8 => SimdFloatVector.MaxLanesInOrder(Vector256.Create<float>(lanes)),
                _ => SimdFloatVector.MaxLanesInOrder(Vector512.Create<float>(lanes)),
            };

            // Then: the results are the same bits, including which zero or NaN wins.
            Assert.Equal(BitConverter.SingleToInt32Bits(expected), BitConverter.SingleToInt32Bits(actual));
        }
    }

    /// <summary>Positive control: here a pairwise sum gives a different float, so a change of order fails.</summary>
    [Theory]
    [InlineData(4, Label = "128-bit-registers")]
    [InlineData(8, Label = "256-bit-registers")]
    [InlineData(16, Label = "512-bit-registers")]
    public void ShouldDifferFromPairwiseSumWhenLanesCancelAtDifferentPoints(int width)
    {
        // Given: 1e8, 1, -1e8, 1, ... where each 1 is lost or kept depending on when the large values cancel.
        float[] lanes = new float[width];
        for (int lane = 0; lane < width; lane++)
        {
            lanes[lane] = (lane % 4) switch
            {
                0 => 1e8F,
                2 => -1e8F,
                _ => 1.0F,
            };
        }

        // When: the register reduction runs, and a pairwise tree adds the same lanes.
        float actual = RegisterSum(0.0F, lanes);

        // Then: it equals the lane-order sum, which differs from the pairwise sum on these lanes.
        Assert.Equal(BitConverter.SingleToInt32Bits(LoopSum(0.0F, lanes)), BitConverter.SingleToInt32Bits(actual));
        Assert.NotEqual(BitConverter.SingleToInt32Bits(PairwiseSum(lanes)), BitConverter.SingleToInt32Bits(actual));
    }

    /// <summary>Verifies the width the kernels select reduces exactly like its lane-order loop.</summary>
    [Fact]
    public void ShouldAddAndCompareLanesInOrderWhenTheSelectedRegisterIsReduced()
    {
        // Given: one register of the selected width, holding values whose sum depends on the order.
        float[] lanes = new float[SimdExecution.LaneCount];
        for (int lane = 0; lane < lanes.Length; lane++)
        {
            lanes[lane] = (lane % 4) switch
            {
                0 => 1e8F,
                2 => -1e8F,
                _ => 1.0F + lane,
            };
        }
        SimdFloatVector register = new(lanes);

        // When: the kernels' reductions run on it.
        float sum = register.AddLanesInOrder(0.0F);
        float maximum = register.MaxLanesInOrder();

        // Then: both equal the lane-order loops.
        Assert.Equal(BitConverter.SingleToInt32Bits(LoopSum(0.0F, lanes)), BitConverter.SingleToInt32Bits(sum));
        Assert.Equal(1e8F, maximum);
    }

    private static float RegisterSum(float seed, float[] lanes) =>
        lanes.Length switch
        {
            4 => SimdFloatVector.AddLanesInOrder(seed, Vector128.Create<float>(lanes)),
            8 => SimdFloatVector.AddLanesInOrder(seed, Vector256.Create<float>(lanes)),
            _ => SimdFloatVector.AddLanesInOrder(seed, Vector512.Create<float>(lanes)),
        };

    private static float LoopSum(float seed, float[] lanes)
    {
        float sum = seed;
        foreach (float lane in lanes)
        {
            sum += lane;
        }
        return sum;
    }

    private static float PairwiseSum(ReadOnlySpan<float> lanes) =>
        lanes.Length == 1
            ? lanes[0]
            : PairwiseSum(lanes[..(lanes.Length / 2)]) + PairwiseSum(lanes[(lanes.Length / 2)..]);

    // SplitMix64: its arithmetic wraps by design.
    private static ulong NextRandom(ref ulong state)
    {
        unchecked
        {
            state += 0x9E3779B97F4A7C15UL;
            ulong value = state;
            value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9UL;
            value = (value ^ (value >> 27)) * 0x94D049BB133111EBUL;
            return value ^ (value >> 31);
        }
    }

    private static IEnumerable<float[]> Cases(int width)
    {
        ulong state = 20261112UL + (ulong)width;
        for (int index = 0; index < RandomVectors; index++)
        {
            float[] lanes = new float[width];
            for (int lane = 0; lane < width; lane++)
            {
                // Random sign, decimal exponent -30..30 and mantissa, from a fixed SplitMix64 stream.
                ulong bits = NextRandom(ref state);
                float magnitude = MathF.Pow(10.0F, (int)(bits % 61) - 30) * ((bits >> 40) / (float)(1UL << 24));
                lanes[lane] = (bits & (1UL << 32)) == 0 ? magnitude : -magnitude;
            }
            yield return lanes;
        }
        float[] specials =
        [
            0.0F,
            -0.0F,
            float.PositiveInfinity,
            float.NegativeInfinity,
            float.NaN,
            BitConverter.Int32BitsToSingle(0x7FC01234),
            float.Epsilon,
            -float.MaxValue,
        ];
        foreach (float special in specials)
        {
            for (int position = 0; position < width; position++)
            {
                float[] lanes = new float[width];
                Array.Fill(lanes, 1.5F);
                lanes[position] = special;
                yield return lanes;
                float[] zeros = new float[width];
                Array.Fill(zeros, -0.0F);
                zeros[position] = special;
                yield return zeros;
            }
        }
        float[] infinities = new float[width];
        for (int lane = 0; lane < width; lane++)
        {
            infinities[lane] = lane % 2 == 0 ? float.PositiveInfinity : float.NegativeInfinity;
        }
        yield return infinities;
    }
}
