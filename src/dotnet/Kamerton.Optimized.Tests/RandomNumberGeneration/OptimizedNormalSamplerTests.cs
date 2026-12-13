using Kamerton.Optimized.RandomNumberGeneration;
using Kamerton.TestSupport.Parameter;

namespace Kamerton.Optimized.Tests.RandomNumberGeneration;

/// <summary>Verifies dotnet_optimized owns the frozen bounded-normal address schedule.</summary>
public sealed class OptimizedNormalSamplerTests : NormalSamplerAddressSuite
{
    internal override (ulong StreamId, ulong BlockCounter, int FirstLane, int SecondLane) DeriveAddress(
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        uint samplerAttempt
    )
    {
        return NormalSampler.Address(randomMatrixOrdinal, elementIndex, samplerAttempt);
    }
}
