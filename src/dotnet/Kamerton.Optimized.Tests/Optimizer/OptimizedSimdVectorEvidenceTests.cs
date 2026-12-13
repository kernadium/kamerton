using System;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.OptimizerSupport;
using Xunit;
using static Kamerton.Optimized.Tests.Optimizer.WhenOptimizedQ8MomentBlocksAreTranscoded;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>
/// Verifies full-block vector-lane q8 quantization and decoding literals on exact ties, subnormals,
/// and signed zeros, plus noncontracting vector-lane AdamW rounding.
/// </summary>
public sealed class OptimizedSimdVectorEvidenceTests
{
    /// <summary>
    /// Verifies 256-element vector lanes preserve literal codes and decoded words on ties and subnormals.
    /// </summary>
    [Fact]
    public void ShouldMatchLiteralCodesAndDecodedWordsWhenVectorLanesHoldTiesSubnormalsAndSignedZeros()
    {
        // Given: Full 256-element blocks placing ties, subnormals, and both signed zeros inside vector lanes.
        float[] signedUnit = new float[256];
        signedUnit[0] = BitConverter.UInt32BitsToSingle(0x0000_0000U);
        signedUnit[1] = BitConverter.UInt32BitsToSingle(0x8000_0000U);
        signedUnit[2] = BitConverter.UInt32BitsToSingle(0x0000_0001U);
        signedUnit[3] = BitConverter.UInt32BitsToSingle(0x8000_0001U);
        signedUnit[4] = BitConverter.UInt32BitsToSingle(0xBF78_CCCDU);
        signedUnit[5] = BitConverter.UInt32BitsToSingle(0xBF78_CCCCU);
        signedUnit[6] = BitConverter.UInt32BitsToSingle(0xB493_A3B7U);
        signedUnit[7] = BitConverter.UInt32BitsToSingle(0xB493_A3B6U);
        signedUnit[8] = BitConverter.UInt32BitsToSingle(0x3493_A3B7U);
        signedUnit[9] = BitConverter.UInt32BitsToSingle(0x3493_A3B8U);
        signedUnit[16] = 1.0F;

        float[] signedSubnormal = new float[256];
        signedSubnormal[0] = BitConverter.UInt32BitsToSingle(0x0000_0009U);
        signedSubnormal[1] = BitConverter.UInt32BitsToSingle(0x8000_0009U);
        signedSubnormal[2] = BitConverter.UInt32BitsToSingle(0x0000_0000U);
        signedSubnormal[3] = BitConverter.UInt32BitsToSingle(0x8000_0000U);
        signedSubnormal[16] = BitConverter.UInt32BitsToSingle(0x0000_004FU);

        float[] unsignedUnit = new float[256];
        unsignedUnit[0] = BitConverter.UInt32BitsToSingle(0x0000_0000U);
        unsignedUnit[1] = BitConverter.UInt32BitsToSingle(0x8000_0000U);
        unsignedUnit[2] = BitConverter.UInt32BitsToSingle(0x0000_0001U);
        unsignedUnit[3] = BitConverter.UInt32BitsToSingle(0x35C2_9D9EU);
        unsignedUnit[4] = BitConverter.UInt32BitsToSingle(0x35C2_9D9FU);
        unsignedUnit[16] = 1.0F;

        // When: The codec encodes and decodes all three full blocks through vector lanes and DecodeBlock.
        AssertBlockLiterals(
            OptimizerMomentKind.First,
            signedUnit,
            0x3F80_0000U,
            [
                (0, 127, 0x0000_0000U),
                (1, 127, 0x0000_0000U),
                (2, 127, 0x0000_0000U),
                (3, 127, 0x0000_0000U),
                (4, 1, 0xBF7A_999AU),
                (5, 2, 0xBF77_0000U),
                (6, 126, 0xB513_A3B7U),
                (7, 127, 0x0000_0000U),
                (8, 127, 0x0000_0000U),
                (9, 128, 0x3513_A3B7U),
                (16, 255, 0x3F80_0000U),
            ]
        );
        AssertBlockLiterals(
            OptimizerMomentKind.First,
            signedSubnormal,
            0x0000_004FU,
            [
                (0, 191, 0x0000_0008U),
                (1, 63, 0x8000_0008U),
                (2, 127, 0x0000_0000U),
                (3, 127, 0x0000_0000U),
                (16, 255, 0x0000_004FU),
            ]
        );
        AssertBlockLiterals(
            OptimizerMomentKind.Second,
            unsignedUnit,
            0x3F80_0000U,
            [
                (0, 0, 0x336C_3924U),
                (1, 0, 0x336C_3924U),
                (2, 0, 0x336C_3924U),
                (3, 2, 0x3550_0998U),
                (4, 3, 0x360E_9B38U),
                (16, 255, 0x3F80_0000U),
            ]
        );

        // Then: Every literal scale word, quantized byte code, and decoded binary32 word matches exactly.
    }

    /// <summary>Verifies vectorized AdamW preserves separate multiply and add/subtract roundings without FMA.</summary>
    [Fact]
    public void ShouldAvoidFmaContractionWhenVectorAdamWAppliesInVectorLanes()
    {
        // Given: A 32-lane block where (1 + 2^-23) * (1 - 2^-23) rounds to 1.0F separately, or 1 - 2^-46 if fused.
        float onePlusEps = BitConverter.UInt32BitsToSingle(0x3F80_0001U);
        float oneMinusEps = BitConverter.UInt32BitsToSingle(0x3F7F_FFFEU);
        AdamWParameterUpdatePlan decayPlan = new(
            BetaOne: 0.5F,
            BetaTwo: 0.5F,
            OneMinusBetaOne: 0.5F,
            OneMinusBetaTwo: 0.5F,
            LearningRate: 2.0F,
            OptimizerEpsilon: 1.0F,
            DecayMultiplier: oneMinusEps
        );
        AdamWCohortUpdatePlan cohortPlan = new(FirstCorrection: 0.5F, SecondCorrection: 0.5F);
        float[] parameters = new float[32];
        float[] gradients = new float[32];
        float[] firstMoments = new float[32];
        float[] secondMoments = new float[32];
        Array.Fill(parameters, onePlusEps);
        Array.Fill(gradients, 1.0F);

        // When: Vectorized ApplyBlock executes across full SIMD lanes.
        AdamWUpdateLaw.ApplyBlock(decayPlan, cohortPlan, parameters, gradients, firstMoments, secondMoments);

        // Then: Every lane rounds masterParameter * decayMultiplier to 1.0F before subtracting 1.0F, yielding +0.0F.
        Assert.All(parameters, value => Assert.Equal(0U, BitConverter.SingleToUInt32Bits(value)));
    }

    private static void AssertBlockLiterals(
        OptimizerMomentKind momentKind,
        float[] values,
        uint expectedScaleBits,
        (int Lane, byte Code, uint DecodedBits)[] expectations
    )
    {
        BlockwiseQ8MomentStorage encoded = OptimizerQ8MomentCodec.Encode(Descriptor(values.Length), momentKind, values);
        float[] decoded = new float[values.Length];
        OptimizerQ8MomentCodec.DecodeBlock(encoded, 0, decoded);
        Assert.Equal([expectedScaleBits], [BitConverter.SingleToUInt32Bits(encoded.Scales[0])]);
        foreach ((int lane, byte expectedCode, uint expectedDecodedBits) in expectations)
        {
            Assert.Equal(expectedCode, encoded.Codes[lane]);
            Assert.Equal(expectedDecodedBits, BitConverter.SingleToUInt32Bits(decoded[lane]));
        }
    }
}
