using System;
using Kamerton.Educational.Optimizer.Q8;
using Kamerton.OptimizerSupport;
using Kamerton.TestSupport.Optimizer;
using Xunit;
using static Kamerton.Educational.Tests.Optimizer.Q8.OptimizerQ8MomentCodecTestContext;

namespace Kamerton.Educational.Tests.Optimizer.Q8;

/// <summary>Verifies deterministic OPT-STATE-001 q8 moment production and reconstruction.</summary>
public sealed class OptimizerQ8MomentCodecTests : OptimizerQ8MomentCodecSuite
{
    internal override BlockwiseQ8MomentStorage Encode(
        ParameterShapeDescriptor descriptor,
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> values
    )
    {
        return OptimizerQ8MomentCodec.Encode(descriptor, momentKind, values);
    }

    internal override float[] Decode(BlockwiseQ8MomentStorage storage)
    {
        return OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(storage);
    }

    /// <summary>Verifies every frozen scale-one signed producer and decoder word.</summary>
    [Fact]
    public void ShouldMatchSignedKnownAnswerWhenScaleIsOne()
    {
        // Given: Both signed zeros and every frozen signed scale-one known value
        float[] values = [-1.0F, -0.5F, -0.1F, -0.01F, -0.0001F, -0.0F, 0.0F, 0.0001F, 0.01F, 0.1F, 0.5F, 1.0F];

        // When: The signed codec encodes and decodes the single nonzero-scale block
        BlockwiseQ8MomentStorage encoded = OptimizerQ8MomentCodec.Encode(
            Descriptor(values.Length),
            OptimizerMomentKind.First,
            values
        );
        float[] decoded = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(encoded);

        // Then: Every code, sole-zero word, and decoded binary32 word is exact
        Assert.Equal([0, 35, 64, 96, 120, 127, 127, 134, 158, 190, 219, 255], encoded.Codes.ToArray());
        Assert.Equal([0x3F80_0000U], Bits(encoded.Scales));
        Assert.Equal(
            [
                0xBF7E_3333U,
                0xBF00_3333U,
                0xBDC9_EB85U,
                0xBC1F_3B64U,
                0xB8BA_1F4BU,
                0x0000_0000U,
                0x0000_0000U,
                0x38BA_1F4BU,
                0x3C1F_3B64U,
                0x3DC9_EB85U,
                0x3F00_3333U,
                0x3F80_0000U,
            ],
            Bits(decoded)
        );
    }

    /// <summary>Verifies every frozen scale-one unsigned producer and decoder word.</summary>
    [Fact]
    public void ShouldMatchUnsignedKnownAnswerWhenScaleIsOne()
    {
        // Given: Every frozen unsigned scale-one second-moment value
        float[] values = [0.0F, 1.0e-8F, 1.0e-6F, 1.0e-4F, 0.01F, 0.1F, 0.5F, 1.0F];

        // When: The unsigned codec encodes and decodes the single block
        BlockwiseQ8MomentStorage encoded = OptimizerQ8MomentCodec.Encode(
            Descriptor(values.Length),
            OptimizerMomentKind.Second,
            values
        );
        float[] decoded = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(encoded);

        // Then: Every code and decoded binary32 word matches the frozen vector
        Assert.Equal([0, 0, 2, 14, 62, 126, 183, 255], encoded.Codes.ToArray());
        Assert.Equal([0x3F80_0000U], Bits(encoded.Scales));
        Assert.Equal(
            [
                0x336C_3924U,
                0x336C_3924U,
                0x3550_0998U,
                0x38C5_EB31U,
                0x3C21_8937U,
                0x3DCB_5C29U,
                0x3EFE_9999U,
                0x3F80_0000U,
            ],
            Bits(decoded)
        );
    }

    /// <summary>Verifies zero-block canonicalization across a final partial block.</summary>
    [Fact]
    public void ShouldCanonicalizeSoleZeroCodeWhenEveryBlockMagnitudeIsZero()
    {
        // Given: Signed negative zeros and unsigned zeros spanning two tensor-local blocks
        float[] firstValues = new float[257];
        Array.Fill(firstValues, -0.0F);
        float[] secondValues = new float[257];

        // When: Both logical moments are encoded through a one-element final block
        BlockwiseQ8MomentStorage first = OptimizerQ8MomentCodec.Encode(
            Descriptor(firstValues.Length),
            OptimizerMomentKind.First,
            firstValues
        );
        BlockwiseQ8MomentStorage second = OptimizerQ8MomentCodec.Encode(
            Descriptor(secondValues.Length),
            OptimizerMomentKind.Second,
            secondValues
        );

        // Then: Every scale is positive zero and every code is its canonical zero code
        Assert.All(first.Codes.ToArray(), code => Assert.Equal(127, code));
        Assert.All(second.Codes.ToArray(), code => Assert.Equal(0, code));
        Assert.Equal([0U, 0U], Bits(first.Scales));
        Assert.Equal([0U, 0U], Bits(second.Scales));
    }

    /// <summary>Verifies complete integrated payload identities across seventeen blocks.</summary>
    [Fact]
    public void ShouldMatchPayloadDigestsWhenMatrixHas4097Elements()
    {
        // Given: Signed zeros, interior values, fifteen zero blocks, and partial final blocks
        float[] firstValues = new float[4097];
        firstValues[0] = 1.0F;
        firstValues[1] = -0.0F;
        firstValues[3] = 0.5078125F;
        firstValues[^1] = -0.25F;
        float[] secondValues = new float[4097];
        secondValues[0] = 1.0F;
        secondValues[1] = 0.12109375F;
        secondValues[3] = 0.5F;
        secondValues[^1] = 0.0625F;

        // When: Both moments traverse every tensor-local block
        BlockwiseQ8MomentStorage first = OptimizerQ8MomentCodec.Encode(
            Descriptor(firstValues.Length),
            OptimizerMomentKind.First,
            firstValues
        );
        BlockwiseQ8MomentStorage second = OptimizerQ8MomentCodec.Encode(
            Descriptor(secondValues.Length),
            OptimizerMomentKind.Second,
            secondValues
        );

        // Then: Complete code and little-endian scale payload digests match canonical vectors
        Assert.Equal("d88b4336d3cd96b1d40ecdfc4fd2c6044813cbef343a57cb02e4e8ab6a2eaedc", Digest(first.Codes));
        Assert.Equal(
            "ed3fe6dc89e6eddfdeb887246268344798b4b0f3364e533a71b2beb857a536bb",
            Digest(EncodeLittleEndian(first.Scales))
        );
        Assert.Equal("141ff03227fa037239f74028506cfcdeab3b31d9fe83cf9fd21285ae2713beb2", Digest(second.Codes));
        Assert.Equal(
            "bd9217535fb8c2509e4ae6c298df7352ed1171ff93df977016b65370cbe82263",
            Digest(EncodeLittleEndian(second.Scales))
        );
    }
}
