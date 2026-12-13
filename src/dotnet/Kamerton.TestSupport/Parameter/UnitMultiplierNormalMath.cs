using System;
using Kamerton.RandomNumberGeneration;
using Xunit;

namespace Kamerton.TestSupport.Parameter;

/// <summary>Deterministic normal-math test double with strict domain checks and optional third-log fault.</summary>
internal sealed class UnitMultiplierNormalMath(InvalidOperationException? failureOnThirdLog = null) : INormalMath
{
    internal int OperationCount { get; private set; }

    internal int LogCallCount { get; private set; }

    string INormalMath.Identity =>
        failureOnThirdLog is null ? "unit_multiplier_test_double" : "throw_after_partial_materialization_test_double";

    float INormalMath.Log32(float value)
    {
        Assert.True(value is > 0.0F and < 1.0F);
        OperationCount++;
        LogCallCount++;
        return failureOnThirdLog is not null && LogCallCount >= 3 ? throw failureOnThirdLog : -0.5F;
    }

    float INormalMath.Divide32(float numerator, float denominator)
    {
        Assert.Equal(1.0F, numerator);
        Assert.True(denominator is > 0.0F and < 1.0F);
        OperationCount++;
        return 1.0F;
    }

    float INormalMath.SquareRoot32(float value)
    {
        Assert.Equal(1.0F, value);
        OperationCount++;
        return 1.0F;
    }
}
