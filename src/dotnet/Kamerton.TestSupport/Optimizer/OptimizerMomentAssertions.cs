using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.TestSupport.Optimizer;

/// <summary>
/// Bit-exact equality of two optimizer moment storages; each engine test reads both from its own engine.
/// </summary>
internal static class OptimizerMomentAssertions
{
    internal static void AssertMoment(OptimizerMomentStorage expected, OptimizerMomentStorage actual)
    {
        if (expected is Binary32MomentStorage binary)
        {
            Assert.Equal(
                binary.Values.ToArray().Select(BitConverter.SingleToUInt32Bits),
                Assert.IsType<Binary32MomentStorage>(actual).Values.ToArray().Select(BitConverter.SingleToUInt32Bits)
            );
        }
        else
        {
            BlockwiseQ8MomentStorage q8 = Assert.IsType<BlockwiseQ8MomentStorage>(expected);
            BlockwiseQ8MomentStorage actualQ8 = Assert.IsType<BlockwiseQ8MomentStorage>(actual);
            Assert.Equal(q8.Codes.ToArray(), actualQ8.Codes.ToArray());
            Assert.Equal(
                q8.Scales.ToArray().Select(BitConverter.SingleToUInt32Bits),
                actualQ8.Scales.ToArray().Select(BitConverter.SingleToUInt32Bits)
            );
        }
    }

    internal static void AssertParameterMomentsAndCohorts(
        IReadOnlyList<OptimizerParameterMomentState> expectedPayload,
        IReadOnlyList<OptimizerParameterMomentState> actualPayload,
        ReadOnlySpan<float> expectedFirstBetaProduct,
        ReadOnlySpan<float> actualFirstBetaProduct,
        ReadOnlySpan<float> expectedSecondBetaProduct,
        ReadOnlySpan<float> actualSecondBetaProduct
    )
    {
        Assert.Equal(expectedPayload.Count, actualPayload.Count);
        for (int index = 0; index < expectedPayload.Count; index++)
        {
            AssertMoment(expectedPayload[index].FirstMoment, actualPayload[index].FirstMoment);
            AssertMoment(expectedPayload[index].SecondMoment, actualPayload[index].SecondMoment);
        }

        Assert.Equal(expectedFirstBetaProduct, actualFirstBetaProduct);
        Assert.Equal(expectedSecondBetaProduct, actualSecondBetaProduct);
    }
}
