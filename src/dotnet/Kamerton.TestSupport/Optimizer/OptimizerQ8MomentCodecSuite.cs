using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.TestSupport.Optimizer;

/// <summary>
/// Shared q8 moment-codec known answers for ties, subnormals, exact binary32 decoding, partial final blocks, and
/// negative absmax scaling; each engine supplies its own encoder and decoder.
/// </summary>
public abstract class OptimizerQ8MomentCodecSuite
{
    /// <summary>Encodes moment values into blockwise q8 storage with the engine's codec.</summary>
    internal abstract BlockwiseQ8MomentStorage Encode(
        ParameterShapeDescriptor descriptor,
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> values
    );

    /// <summary>Decodes blockwise q8 moment storage with the engine's binary32 arithmetic.</summary>
    internal abstract float[] Decode(BlockwiseQ8MomentStorage storage);

    /// <summary>Builds one exact matrix descriptor for focused codec testing.</summary>
    internal static ParameterShapeDescriptor MatrixDescriptor(int elementCount)
    {
        return new ParameterShapeDescriptor(
            new ParameterName("input_projection.weight"),
            new TensorShape([1UL, checked((ulong)elementCount)]),
            ParameterKind.MatrixWeight,
            GraphParameterRole.InputProjectionWeight,
            blockOrdinal: null
        );
    }

    /// <summary>Verifies a codebook-distance tie selects the lower byte code.</summary>
    /// <param name="firstMoment">Whether the signed first-moment table is selected.</param>
    /// <param name="midpointBits">The exact binary32 midpoint word.</param>
    /// <param name="expectedCode">The lower byte code at the tie.</param>
    [Theory]
    [InlineData(true, 0x3F05_9999U, 220, Label = "signed-midpoint")]
    [InlineData(false, 0x3DF8_0000U, 129, Label = "unsigned-midpoint")]
    public void ShouldChooseLowerCodeWhenCodebookDistancesTie(bool firstMoment, uint midpointBits, int expectedCode)
    {
        // Given: An exact codebook midpoint followed by an endpoint that fixes scale to one.
        float[] values = [BitConverter.UInt32BitsToSingle(midpointBits), 1.0F];

        // When: Binary32 normalization and binary64 distance selection encode the values.
        BlockwiseQ8MomentStorage encoded = Encode(
            MatrixDescriptor(values.Length),
            firstMoment ? OptimizerMomentKind.First : OptimizerMomentKind.Second,
            values
        );

        // Then: The lower numeric byte code wins the exact tie.
        Assert.Equal(expectedCode, encoded.Codes[0]);
    }

    /// <summary>Verifies subnormal normalization keeps the frozen producer bytes.</summary>
    /// <param name="firstValueBits">The first source binary32 word.</param>
    /// <param name="secondValueBits">The second source binary32 word.</param>
    /// <param name="scaleBits">The endpoint source and expected scale word.</param>
    /// <param name="firstCode">The expected first byte code.</param>
    /// <param name="secondCode">The expected second byte code.</param>
    [Theory]
    [InlineData(0x0000_0001U, 0x8000_0001U, 0x006C_E3EEU, 127, 127, Label = "duplicate-zero-lower-code")]
    [InlineData(0x0000_0009U, 0x8000_0009U, 0x0000_004FU, 191, 63, Label = "double-rounding-sensitive-codes")]
    public void ShouldMatchProducerBytesWhenValuesAreSubnormal(
        uint firstValueBits,
        uint secondValueBits,
        uint scaleBits,
        int firstCode,
        int secondCode
    )
    {
        // Given: A signed-subnormal producer row and its scale-setting endpoint.
        float[] values =
        [
            BitConverter.UInt32BitsToSingle(firstValueBits),
            BitConverter.UInt32BitsToSingle(secondValueBits),
            BitConverter.UInt32BitsToSingle(scaleBits),
        ];

        // When: Exact binary32 RNE division drives q8 code selection.
        BlockwiseQ8MomentStorage encoded = Encode(MatrixDescriptor(values.Length), OptimizerMomentKind.First, values);

        // Then: The double-rounding-sensitive codes and maximum-magnitude scale stay pinned.
        Assert.Equal([checked((byte)firstCode), checked((byte)secondCode), (byte)255], encoded.Codes.ToArray());
        Assert.Equal([scaleBits], OptimizerQ8PositiveMinimumSuite.Bits(encoded.Scales));
    }

    /// <summary>Verifies tensor-local block count and endpoint reconstruction boundaries.</summary>
    /// <param name="elementCount">The logical tensor length.</param>
    /// <param name="scaleCount">The required tensor-local scale count.</param>
    [Theory]
    [InlineData(1, 1, Label = "one-element")]
    [InlineData(255, 1, Label = "full-minus-one")]
    [InlineData(257, 2, Label = "full-plus-one")]
    public void ShouldRoundTripEndpointsWhenFinalBlockIsPartial(int elementCount, int scaleCount)
    {
        // Given: A unit-valued tensor at one codec block boundary.
        float[] values = new float[elementCount];
        Array.Fill(values, 1.0F);

        // When: Tensor-local encoding and decoding traverse the final block.
        BlockwiseQ8MomentStorage encoded = Encode(MatrixDescriptor(values.Length), OptimizerMomentKind.First, values);
        float[] decoded = Decode(encoded);

        // Then: The scale count, endpoint codes, and decoded words are exact.
        Assert.Equal(scaleCount, encoded.Scales.Length);
        Assert.All(encoded.Codes.ToArray(), code => Assert.Equal(byte.MaxValue, code));
        Assert.Equal(OptimizerQ8PositiveMinimumSuite.Bits(values), OptimizerQ8PositiveMinimumSuite.Bits(decoded));
    }

    /// <summary>Verifies a negative absmax keeps its scale despite the truncated codebook endpoint.</summary>
    [Fact]
    public void ShouldKeepOriginalScaleWhenNegativeAbsmaxSelectsCodeZero()
    {
        // Given: A block whose largest magnitude is the negative half.
        float[] values = [-0.5F, -0.25F];

        // When: The signed producer derives the scale and encodes the block.
        BlockwiseQ8MomentStorage encoded = Encode(MatrixDescriptor(values.Length), OptimizerMomentKind.First, values);
        float[] decoded = Decode(encoded);

        // Then: Code zero represents the normalized absmax without changing its scale.
        Assert.Equal((byte)0, encoded.Codes[0]);
        Assert.Equal([0x3F00_0000U], OptimizerQ8PositiveMinimumSuite.Bits(encoded.Scales));
        Assert.Equal(0xBEFE_3333U, OptimizerQ8PositiveMinimumSuite.Bits(decoded)[0]);
    }

    /// <summary>Verifies multiplication uses exact binary32 RNE at sensitive scales.</summary>
    /// <param name="momentCode">The signed code whose lookup value is multiplied.</param>
    /// <param name="scaleBits">The exact block-scale binary32 word.</param>
    /// <param name="expectedBits">The exact decoded binary32 word.</param>
    [Theory]
    [InlineData(1, 0x3DCC_CCCDU, 0xBDC8_7AE2U, Label = "nonpower-scale")]
    [InlineData(120, 0x006C_E3EEU, 0x8000_0279U, Label = "subnormal-result")]
    public void ShouldMatchDecodedWordWhenProductNeedsExactRoundToEven(
        int momentCode,
        uint scaleBits,
        uint expectedBits
    )
    {
        // Given: A rounding-sensitive signed code followed by a unit endpoint in one block.
        BlockwiseQ8MomentStorage storage = OptimizerQ8PositiveMinimumSuite.CreateAuthenticated(
            2,
            OptimizerMomentKind.First,
            [checked((byte)momentCode), OptimizerQ8Codebooks.UnitEndpointCode],
            [BitConverter.UInt32BitsToSingle(scaleBits)]
        );

        // When: Exact-rational binary32 multiplication decodes both elements.
        float[] decoded = Decode(storage);

        // Then: The sensitive product and endpoint retain their canonical words.
        Assert.Equal([expectedBits, scaleBits], OptimizerQ8PositiveMinimumSuite.Bits(decoded));
    }
}
