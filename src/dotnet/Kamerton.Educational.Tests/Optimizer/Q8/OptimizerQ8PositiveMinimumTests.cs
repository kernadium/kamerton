using Kamerton.Educational.Optimizer.Q8;
using Kamerton.OptimizerSupport;
using Kamerton.TestSupport.Optimizer;
using static Kamerton.Educational.Tests.Optimizer.Q8.OptimizerQ8MomentCodecTestContext;

namespace Kamerton.Educational.Tests.Optimizer.Q8;

/// <summary>Verifies zero-free unsigned storage without changing arithmetic zero in the educational engine.</summary>
public sealed class WhenUnsignedMomentMinimumIsPositive : OptimizerQ8PositiveMinimumSuite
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
