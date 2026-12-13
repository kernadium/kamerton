using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.Q8;
using Kamerton.OptimizerSupport;
using Xunit;
using static Kamerton.Educational.Tests.Optimizer.Q8.OptimizerQ8MomentCodecTestContext;

namespace Kamerton.Educational.Tests.Optimizer.Q8;

/// <summary>Verifies q8 codec endpoint, refusal, and ownership boundaries.</summary>
public sealed class OptimizerQ8MomentCodecContractTests
{
    /// <summary>Verifies bounded block helpers preserve the complete codec representation.</summary>
    [Fact]
    public void ShouldMatchWholeTensorCodecWhenBlockHelpersProcessPartialTail()
    {
        // Given: One full q8 block plus a nonzero one-element tail and its complete encoding
        float[] values = new float[257];
        values[0] = 1.0F;
        values[1] = -0.0F;
        values[127] = -0.25F;
        values[^1] = -0.5F;
        BlockwiseQ8MomentStorage complete = OptimizerQ8MomentCodec.Encode(
            Descriptor(values.Length),
            OptimizerMomentKind.First,
            values
        );
        float[] completeDecoded = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(complete);
        byte[] blockCodes = new byte[values.Length];
        float[] blockScales = new float[complete.Scales.Length];
        float[] blockDecoded = new float[values.Length];

        // When: Each original block is encoded and the authenticated storage is separately decoded
        for (int blockNumber = 0; blockNumber < blockScales.Length; blockNumber++)
        {
            int start = blockNumber * 256;
            int length = Math.Min(256, values.Length - start);
            Span<float> decodedBlock = blockDecoded.AsSpan(start, length);
            OptimizerQ8MomentTraversal.DecodeBlock<OptimizerQ8Binary32Arithmetic>(complete, blockNumber, decodedBlock);
            blockScales[blockNumber] = OptimizerQ8MomentCodec.EncodeBlock(
                OptimizerMomentKind.First,
                values.AsSpan(start, length),
                blockCodes.AsSpan(start, length)
            );
        }

        // Then: Both paths produce identical logical words, codes, and scale words
        Assert.Equal(Bits(completeDecoded), Bits(blockDecoded));
        Assert.Equal(complete.Codes.ToArray(), blockCodes);
        Assert.Equal(Bits(complete.Scales), Bits(blockScales));
    }

    /// <summary>Verifies block encoding refuses incomplete or unbounded scratch extents.</summary>
    /// <param name="logicalLength">The supplied logical block length.</param>
    /// <param name="codeLength">The supplied destination-code length.</param>
    [Theory]
    [InlineData(0, 0, Label = "empty-block")]
    [InlineData(257, 257, Label = "larger-than-codec-block")]
    [InlineData(2, 1, Label = "mismatched-destination")]
    public void ShouldRefuseBlockEncodingWhenScratchExtentIsInvalid(int logicalLength, int codeLength)
    {
        // Given: Logical and code buffers outside the exact one-block extent contract
        float[] logical = new float[logicalLength];
        byte[] codes = new byte[codeLength];

        // When: The bounded block producer authenticates both extents
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerQ8MomentCodec.EncodeBlock(OptimizerMomentKind.First, logical, codes)
        );

        // Then: It refuses before returning a scale or partial code payload
        Assert.Contains("[1,256]", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies the largest finite scale survives endpoint reconstruction.</summary>
    [Fact]
    public void ShouldPreserveMaximumFiniteBitsWhenEndpointIsDecoded()
    {
        // Given: The largest finite binary32 scale paired with the unit endpoint code
        ParameterShapeDescriptor descriptor = Descriptor(1);
        BlockwiseQ8MomentStorage storage = BlockwiseQ8MomentStorage.CreateAuthenticated(
            descriptor,
            OptimizerMomentKind.First,
            [OptimizerQ8Codebooks.UnitEndpointCode],
            [BitConverter.UInt32BitsToSingle(0x7F7F_FFFFU)]
        );

        // When: Exact-rational binary32 multiplication decodes the endpoint
        float[] decoded = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(storage);

        // Then: The maximum finite word remains exact without overflowing
        Assert.Equal([0x7F7F_FFFFU], Bits(decoded));
    }

    /// <summary>Verifies no encoding is returned for an invalid logical second moment.</summary>
    [Fact]
    public void ShouldRefuseNegativeValueWhenEncodingSecondMoment()
    {
        // Given: A finite negative entry in an otherwise valid second moment
        float[] values = [0.0F, -1.0F];

        // When: The unsigned encoder validates the complete logical tensor
        void Encode()
        {
            _ = OptimizerQ8MomentCodec.Encode(Descriptor(values.Length), OptimizerMomentKind.Second, values);
        }

        // Then: The malformed state is refused before storage is published
        OptimizerException error = Assert.Throws<OptimizerException>(Encode);
        Assert.Contains("nonnegative", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies no encoding is returned for nonfinite logical data.</summary>
    /// <param name="value">The nonfinite binary32 input.</param>
    [Theory]
    [InlineData(float.NaN, Label = "not-a-number")]
    [InlineData(float.PositiveInfinity, Label = "positive-infinity")]
    [InlineData(float.NegativeInfinity, Label = "negative-infinity")]
    public void ShouldRefuseLogicalMomentWhenValueIsNonfinite(float value)
    {
        // Given: One nonfinite value in a correctly shaped logical moment
        float[] values = [value];

        // When: Encoding validates the complete logical tensor
        void Encode()
        {
            _ = OptimizerQ8MomentCodec.Encode(Descriptor(values.Length), OptimizerMomentKind.First, values);
        }

        // Then: The value is refused before any q8 storage is published
        OptimizerException error = Assert.Throws<OptimizerException>(Encode);
        Assert.Contains("nonfinite", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies the shape authority cannot be bypassed by a shorter source span.</summary>
    [Fact]
    public void ShouldRefuseLogicalMomentWhenLengthDiffersFromShape()
    {
        // Given: A two-element descriptor and a one-element source span
        ParameterShapeDescriptor descriptor = Descriptor(2);

        // When: Encoding authenticates the logical length against the descriptor
        void Encode()
        {
            _ = OptimizerQ8MomentCodec.Encode(descriptor, OptimizerMomentKind.First, [1.0F]);
        }

        // Then: The mismatched logical tensor is refused before allocation-dependent math
        OptimizerException error = Assert.Throws<OptimizerException>(Encode);
        Assert.Contains("length", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies caller mutations cannot change storage or later reconstructions.</summary>
    [Fact]
    public void ShouldOwnResultsWhenCallerMutatesSourceAndDecodedArray()
    {
        // Given: Caller-owned source values and one completed q8 encoding
        float[] values = [1.0F, -0.0F, 0.25F];
        BlockwiseQ8MomentStorage encoded = OptimizerQ8MomentCodec.Encode(
            Descriptor(values.Length),
            OptimizerMomentKind.First,
            values
        );
        byte[] expectedCodes = encoded.Codes.ToArray();
        float[] firstDecoded = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(encoded);
        uint[] expectedDecoded = Bits(firstDecoded);

        // When: The caller mutates both its source and its first decoded result
        Array.Fill(values, 7.0F);
        Array.Fill(firstDecoded, 9.0F);
        float[] secondDecoded = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(encoded);

        // Then: Storage remains unchanged and the fresh reconstruction owns separate bytes
        Assert.Equal(expectedCodes, encoded.Codes.ToArray());
        Assert.Equal(expectedDecoded, Bits(secondDecoded));
    }
}
