using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Xunit;

namespace Kamerton.TestSupport.Parameter;

/// <summary>Pinned tiny-model parameter bit-vector and generation-identity assertions shared across engines.</summary>
internal static class TinyParameterInitializationAssertions
{
    internal static ModelConfiguration TinyModel(bool outputBias)
    {
        return new ModelConfiguration(
            inputWidth: 1,
            modelWidth: 1,
            intermediateWidth: 1,
            blockCount: 1,
            outputWidth: 1,
            outputBias,
            rmsEpsilon: 1.0E-6
        );
    }

    internal static void AssertPinnedUnitMultiplierRegistry(
        IEnumerable<string> names,
        Func<string, uint[]> bits,
        string generationId,
        int operationCount
    )
    {
        Assert.Equal(
            [
                "input_projection.weight",
                "blocks.00000000.normalization_scale",
                "blocks.00000000.up_projection.weight",
                "blocks.00000000.gate_projection.weight",
                "blocks.00000000.down_projection.weight",
                "final_normalization.normalization_scale",
                "output_projection.weight",
                "output_projection.bias",
            ],
            names
        );
        Assert.Equal([0xBEC6_CE34U], bits("input_projection.weight"));
        Assert.Equal([0xBF3D_F13AU], bits("blocks.00000000.up_projection.weight"));
        Assert.Equal([0x3F24_E880U], bits("blocks.00000000.gate_projection.weight"));
        Assert.Equal([0xBE70_8D10U], bits("blocks.00000000.down_projection.weight"));
        Assert.Equal([0x3ECC_A7FCU], bits("output_projection.weight"));
        Assert.Equal([0x3F80_0000U], bits("blocks.00000000.normalization_scale"));
        Assert.Equal([0x3F80_0000U], bits("final_normalization.normalization_scale"));
        Assert.Equal([0U], bits("output_projection.bias"));
        Assert.Equal("2606281d7fac501d174238f22785c78b46f0f4f8ef8c24a4dd1e636c40f91076", generationId);
        Assert.Equal(15, operationCount);
    }

    internal static void AssertPinnedCanonicalProviderRegistry(Func<string, uint[]> bits, string generationId)
    {
        Assert.Equal([0xBE9E_2D6BU], bits("input_projection.weight"));
        Assert.Equal([0xBF21_9F10U], bits("blocks.00000000.up_projection.weight"));
        Assert.Equal([0x3F98_6B26U], bits("blocks.00000000.gate_projection.weight"));
        Assert.Equal([0xBEAB_1EABU], bits("blocks.00000000.down_projection.weight"));
        Assert.Equal([0x3F7A_C237U], bits("output_projection.weight"));
        Assert.Equal("b4ce620ba9ffc6f93c9601d17ed6dcadbedd69e9e38953e942edc925b48a5bab", generationId);
    }
}
