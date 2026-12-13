using System;

namespace Kamerton.OptimizerSupport;

/// <summary>Engine-owned exact arithmetic, statically bound without per-element delegates.</summary>
internal interface IOptimizerQ8Binary32Arithmetic
{
    static abstract float DivideRoundToEven(float numerator, float denominator);
    static abstract float MultiplyRoundToEven(float leftValue, float rightValue);
}

/// <summary>
/// Engine-owned nearest-code mechanism: dotnet_educational linear scan or dotnet_optimized binary search.
/// </summary>
internal interface IOptimizerQ8NearestCodeSearch
{
    static abstract byte FindNearestCode(float normalized, ReadOnlySpan<float> codebook);
}

/// <summary>Engine-owned validation and scale selection for one tensor-local block.</summary>
internal interface IOptimizerQ8BlockEncoder
{
    static abstract float EncodeBlock(
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> logicalMoment,
        Span<byte> destinationCodes
    );
}
