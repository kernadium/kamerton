using Xunit;

namespace Kamerton.TestSupport.CompletedReset;

/// <summary>The frozen reset-slice inputs and assertions, without an engine implementation.</summary>
internal static class CompletedResetSliceDigestKat
{
    /// <summary>The registered graph parameter whose reset bytes are authenticated.</summary>
    internal const string ParameterCanonicalName = "blocks.00000000.up_projection.weight";

    /// <summary>Returns fresh literal binary32 images: one, signed zero and the smallest subnormal.</summary>
    internal static int[] CreateLaneBits()
    {
        return [0x3F80_0000, int.MinValue, 0x0000_0001];
    }

    /// <summary>Checks both domain separation and the computed digest without producing either.</summary>
    internal static void AssertMatches(string actualDomain, string actualDigest)
    {
        Assert.Equal("kamerton.neuron-reset-slice/v1\0", actualDomain);
        Assert.Equal("5e9385c801b668c68f7d2f431556e760cbb20faef62e6e8b6d8f17aea2c6f29c", actualDigest);
    }
}
