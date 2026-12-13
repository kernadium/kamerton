using System;
using System.Buffers.Binary;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.OptimizerSupport;
using Kamerton.TestSupport.Optimizer;
using Xunit;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>Verifies dotnet_optimized's independent optimized q8 producer and consumer.</summary>
public sealed class WhenOptimizedQ8MomentBlocksAreTranscoded : OptimizerQ8MomentCodecSuite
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

    /// <summary>Verifies optimized materialization retains both frozen payload identities.</summary>
    [Fact]
    public void ShouldMatchFrozenDigestsWhenCodebooksAreMaterialized()
    {
        // Given: dotnet_optimized's independently embedded little-endian codebook payloads.
        OptimizerQ8Codebooks.EnsureAuthenticated();

        // When: Their complete materialized payload identities are computed.
        string signedDigest = Convert.ToHexStringLower(SHA256.HashData(OptimizerQ8Codebooks.SignedFirstMomentPayload));
        string unsignedDigest = Convert.ToHexStringLower(
            SHA256.HashData(OptimizerQ8Codebooks.UnsignedSecondMomentPayload)
        );

        // Then: Both identities remain the exact OPT-STATE-001 values.
        AssertMaterializedPayload(
            OptimizerQ8Codebooks.SignedFirstMomentPayload,
            OptimizerQ8Codebooks.SignedFirstMomentTable
        );
        AssertMaterializedPayload(
            OptimizerQ8Codebooks.UnsignedSecondMomentPayload,
            OptimizerQ8Codebooks.UnsignedSecondMomentTable
        );
        Assert.Equal("e732639a65f497b4ad684bb166a4467708255edd5207757de8b8f0c7e1fda89c", signedDigest);
        Assert.Equal("284627ec834de2ed9ae7938ba0c678234eb451b01f5cb053274000998db5b821", unsignedDigest);
    }

    /// <summary>Verifies logarithmic lookup retains every scale-one known code.</summary>
    [Fact]
    public void ShouldMatchKnownCodesWhenScaleIsOne()
    {
        // Given: Every frozen signed and unsigned scale-one known value.
        float[] signedValues = [-1.0F, -0.5F, -0.1F, -0.01F, -0.0001F, -0.0F, 0.0F, 0.0001F, 0.01F, 0.1F, 0.5F, 1.0F];
        float[] unsignedValues = [0.0F, 1.0e-8F, 1.0e-6F, 1.0e-4F, 0.01F, 0.1F, 0.5F, 1.0F];

        // When: dotnet_optimized encodes both nonzero-scale blocks.
        BlockwiseQ8MomentStorage signed = OptimizerQ8MomentCodec.Encode(
            Descriptor(signedValues.Length),
            OptimizerMomentKind.First,
            signedValues
        );
        BlockwiseQ8MomentStorage unsigned = OptimizerQ8MomentCodec.Encode(
            Descriptor(unsignedValues.Length),
            OptimizerMomentKind.Second,
            unsignedValues
        );

        // Then: Lookup, signed-zero, and endpoint codes match both frozen vectors.
        Assert.Equal([0, 35, 64, 96, 120, 127, 127, 134, 158, 190, 219, 255], signed.Codes.ToArray());
        Assert.Equal([0, 0, 2, 14, 62, 126, 183, 255], unsigned.Codes.ToArray());
        Assert.Equal([0x3F80_0000U], Bits(signed.Scales));
        Assert.Equal([0x3F80_0000U], Bits(unsigned.Scales));
    }

    /// <summary>Verifies validation completes before a caller-owned code span changes.</summary>
    [Fact]
    public void ShouldPreserveDestinationWhenLateLogicalValueIsInvalid()
    {
        // Given: A valid prefix, a late nonfinite value, and sentinel destination bytes.
        float[] values = [1.0F, 0.5F, float.NaN];
        byte[] destination = [0xA1, 0xB2, 0xC3];

        // When: The optimized single validation-and-scale scan refuses the block.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerQ8MomentCodec.EncodeBlock(OptimizerMomentKind.First, values, destination)
        );

        // Then: No partially encoded byte escapes the failed block transaction.
        Assert.Contains("nonfinite", error.Message, StringComparison.Ordinal);
        Assert.Equal([0xA1, 0xB2, 0xC3], destination);
    }

    /// <summary>Builds one exact matrix descriptor for focused codec testing.</summary>
    internal static ParameterShapeDescriptor Descriptor(int elementCount)
    {
        return MatrixDescriptor(elementCount);
    }

    /// <summary>Returns exact binary32 words without numeric conversion.</summary>
    internal static uint[] Bits(ReadOnlySpan<float> values)
    {
        return OptimizerQ8PositiveMinimumSuite.Bits(values);
    }

    /// <summary>Proves the optimized native-endian table matches retained little-endian bytes.</summary>
    private static void AssertMaterializedPayload(ReadOnlySpan<byte> payload, ReadOnlySpan<float> table)
    {
        Assert.Equal(OptimizerQ8Codebooks.EntryCount, table.Length);
        Assert.Equal(OptimizerQ8Codebooks.PayloadByteCount, payload.Length);
        for (int code = 0; code < table.Length; code++)
        {
            uint expectedBits = BinaryPrimitives.ReadUInt32LittleEndian(
                payload.Slice(code * sizeof(float), sizeof(float))
            );
            Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(table[code]));
        }
    }
}
