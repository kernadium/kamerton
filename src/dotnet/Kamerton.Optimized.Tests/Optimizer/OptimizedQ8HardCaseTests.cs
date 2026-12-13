using System;
using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.OptimizerSupport;
using Kamerton.TestSupport.Optimizer;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>The shared q8 hard cases, run against the optimized engine's block encoder and arithmetic.</summary>
public sealed class OptimizedQ8HardCaseTests : OptimizerQ8HardCaseSuite
{
    internal override float EncodeBlock(OptimizerMomentKind momentKind, ReadOnlySpan<float> values, Span<byte> codes)
    {
        return OptimizerQ8MomentCodec.EncodeBlock(momentKind, values, codes);
    }

    internal override float Multiply(float scale, float entry)
    {
        return OptimizerQ8Binary32Arithmetic.MultiplyRoundToEven(scale, entry);
    }
}
