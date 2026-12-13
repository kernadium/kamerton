using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.OptimizerSupport;
using Kamerton.TestSupport.Optimizer;
using static Kamerton.Optimized.Tests.Optimizer.WhenOptimizedQ8MomentBlocksAreTranscoded;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>Verifies optimized unsigned storage uses true zero rather than its table minimum.</summary>
public sealed class WhenOptimizedUnsignedMomentMinimumIsPositive : OptimizerQ8PositiveMinimumSuite
{
    internal override BlockwiseQ8MomentStorage Encode(int elementCount, OptimizerMomentKind kind, float[] values)
    {
        return OptimizerQ8MomentCodec.Encode(Descriptor(elementCount), kind, values);
    }

    internal override float[] Decode(BlockwiseQ8MomentStorage encoded)
    {
        return OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(encoded);
    }
}
