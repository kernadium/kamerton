using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.TestSupport.Optimizer;

/// <summary>Verifies zero-free unsigned storage without changing arithmetic zero.</summary>
public abstract class OptimizerQ8PositiveMinimumSuite
{
    private sealed record TestParameterShape(ParameterName Name, TensorShape Shape) : IOptimizerParameterShape;

    internal static BlockwiseQ8MomentStorage CreateAuthenticated(
        int elementCount,
        OptimizerMomentKind kind,
        byte[] codes,
        float[] scales
    )
    {
        TestParameterShape shape = new(
            new ParameterName("input_projection.weight"),
            new TensorShape([1UL, checked((ulong)elementCount)])
        );
        return BlockwiseQ8MomentStorage.CreateAuthenticated(shape, kind, codes, scales);
    }

    /// <summary>Encodes moment values into blockwise q8 storage.</summary>
    /// <param name="elementCount">The number of elements in the parameter.</param>
    /// <param name="kind">The optimizer moment kind.</param>
    /// <param name="values">The logical values to encode.</param>
    /// <returns>The encoded blockwise q8 moment storage.</returns>
    internal abstract BlockwiseQ8MomentStorage Encode(int elementCount, OptimizerMomentKind kind, float[] values);

    /// <summary>Decodes blockwise q8 moment storage into floating point values.</summary>
    /// <param name="encoded">The encoded blockwise q8 moment storage.</param>
    /// <returns>The decoded floating point values.</returns>
    internal abstract float[] Decode(BlockwiseQ8MomentStorage encoded);

    /// <summary>Converts floating point values to their raw IEEE-754 binary32 representation.</summary>
    /// <param name="values">The floating point values to convert.</param>
    /// <returns>The raw binary32 representation.</returns>
    internal static uint[] Bits(ReadOnlySpan<float> values)
    {
        uint[] bits = new uint[values.Length];
        for (int index = 0; index < values.Length; index++)
        {
            bits[index] = BitConverter.SingleToUInt32Bits(values[index]);
        }

        return bits;
    }

    /// <summary>Separates positive lookup words from decoded positivity at the smallest normal scale.</summary>
    /// <param name="code">The unsigned lookup code.</param>
    /// <param name="expectedBits">The exact one-R32 decoded word.</param>
    [Theory]
    [InlineData(0, 0x0000_0000U, Label = "minimum-underflow")]
    [InlineData(1, 0x0000_0003U, Label = "next-code-subnormal")]
    public void ShouldPreserveUnsignedUnderflowWhenScaleIsTheSmallestNormal(int code, uint expectedBits)
    {
        // Given: A structurally valid positive-scale block with its endpoint present.
        BlockwiseQ8MomentStorage encoded = CreateAuthenticated(
            2,
            OptimizerMomentKind.Second,
            [checked((byte)code), 255],
            [BitConverter.UInt32BitsToSingle(0x0080_0000U)]
        );

        // When: The engine performs its prescribed one-R32 multiplication.
        float[] decoded = Decode(encoded);

        // Then: A positive table entry may still round to zero at a normal scale.
        Assert.Equal([expectedBits, 0x0080_0000U], Bits(decoded));
    }

    /// <summary>Distinguishes canonical zero blocks from a positive unsigned table minimum.</summary>
    /// <param name="scaleBits">The block's exact absmax word.</param>
    /// <param name="decodedZeroBits">The one-R32 readback of a logical zero in this block.</param>
    [Theory]
    [InlineData(0x0000_0000U, 0x0000_0000U, Label = "zero-block")]
    [InlineData(0x3300_0000U, 0x26EC_3924U, Label = "below-table-minimum")]
    [InlineData(0x336C_3924U, 0x2759_F967U, Label = "at-table-minimum")]
    [InlineData(0x3F80_0000U, 0x336C_3924U, Label = "unit-scale")]
    [InlineData(0x0080_0000U, 0x0000_0000U, Label = "smallest-normal")]
    [InlineData(0x0000_0001U, 0x0000_0000U, Label = "smallest-subnormal")]
    public void ShouldUseTrueZeroScaleWhenUnsignedTableHasPositiveMinimum(uint scaleBits, uint decodedZeroBits)
    {
        // Given: A logical zero sharing a block with its exact absmax.
        float[] values = [0.0F, BitConverter.UInt32BitsToSingle(scaleBits)];

        // When: The engine's producer and one-R32 consumer traverse the block.
        BlockwiseQ8MomentStorage encoded = Encode(values.Length, OptimizerMomentKind.Second, values);
        float[] decoded = Decode(encoded);

        // Then: Table entries never act as arithmetic zero; decode may still underflow.
        byte[] expectedCodes = scaleBits == 0U ? [0, 0] : [0, 255];
        Assert.Equal([scaleBits], Bits(encoded.Scales));
        Assert.Equal(expectedCodes, encoded.Codes.ToArray());
        Assert.Equal([decodedZeroBits, scaleBits], Bits(decoded));
    }

    /// <summary>Pins ordinary nearest selection adjacent to the new positive minimum.</summary>
    /// <param name="valueBits">The normalized input word at scale one.</param>
    /// <param name="expectedCode">The selected nearest byte code.</param>
    [Theory]
    [InlineData(0x0000_0000U, 0, Label = "logical-zero")]
    [InlineData(0x336C_3924U, 0, Label = "table-minimum")]
    [InlineData(0x344C_02CEU, 0, Label = "below-boundary")]
    [InlineData(0x344C_02CFU, 1, Label = "above-boundary")]
    public void ShouldKeepNearestSelectionWhenUnsignedMinimumIsPositive(uint valueBits, int expectedCode)
    {
        // Given: Representable neighbors of the exact code-0/code-1 boundary.
        float[] values = [BitConverter.UInt32BitsToSingle(valueBits), 1.0F];

        // When: An endpoint fixes scale one and ordinary nearest selection runs.
        BlockwiseQ8MomentStorage encoded = Encode(values.Length, OptimizerMomentKind.Second, values);

        // Then: No special positive-value floor changes the nearest code.
        Assert.Equal(expectedCode, encoded.Codes[0]);
    }
}
