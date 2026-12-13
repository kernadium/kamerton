using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Xunit;

namespace Kamerton.DataTypes.Tests;

/// <summary>Verifies the numerical dtype registry independently of container wire formats.</summary>
public sealed class WhenElementDTypesAreResolved
{
    /// <summary>Verifies every semantic dtype identity, width, and CLR storage type.</summary>
    [Theory]
    [InlineData((int)ElementDType.Binary32, "fp32", 4, typeof(float), Label = "fp32")]
    [InlineData((int)ElementDType.Binary64, "fp64", 8, typeof(double), Label = "fp64")]
    [InlineData((int)ElementDType.Binary16, "fp16", 2, typeof(Half), Label = "fp16")]
    [InlineData((int)ElementDType.BFloat16, "bf16", 2, typeof(BFloat16), Label = "bf16")]
    [InlineData((int)ElementDType.Unsigned8, "uint8", 1, typeof(byte), Label = "uint8")]
    [InlineData((int)ElementDType.Signed8, "int8", 1, typeof(sbyte), Label = "int8")]
    [InlineData((int)ElementDType.Unsigned32, "uint32", 4, typeof(uint), Label = "uint32")]
    [InlineData((int)ElementDType.Unsigned64, "uint64", 8, typeof(ulong), Label = "uint64")]
    public void ShouldResolveExactRegistryRowWhenDTypeIsKnown(
        int dtypeValue,
        string expectedId,
        int expectedByteCount,
        Type expectedStorageType
    )
    {
        // Given: A known semantic dtype and its expected numerical metadata.
        ElementDType requested = (ElementDType)dtypeValue;

        // When: Its identity, reverse parse, width, and storage type are resolved.
        string observedId = ElementDTypeContract.GetId(requested);
        bool parsed = ElementDTypeContract.TryFromId(expectedId, out ElementDType reparsed);

        // Then: Every numerical field and reverse parse matches without exposing a container wire code.
        Assert.Equal(expectedId, observedId);
        Assert.True(parsed);
        Assert.Equal(requested, reparsed);
        Assert.Equal(expectedByteCount, ElementDTypeContract.GetByteCount(requested));
        Assert.Equal(expectedStorageType, ElementDTypeContract.GetStorageElementType(requested));
    }

    /// <summary>Verifies aliases and case variants never enter the dtype registry.</summary>
    [Theory]
    [InlineData("FP32", Label = "case_variant")]
    [InlineData("float32", Label = "alias")]
    [InlineData("", Label = "empty")]
    public void ShouldRejectWhenDTypeIdIsNotExact(string identifier)
    {
        // Given: An identifier outside the protected exact table.

        // When: Shared dtype parsing attempts to resolve it.
        bool parsed = ElementDTypeContract.TryFromId(identifier, out _);

        // Then: No alias is silently admitted.
        Assert.False(parsed);
    }

    /// <summary>Verifies values outside the closed enum cannot reach registry metadata.</summary>
    [Fact]
    public void ShouldRejectMetadataWhenDTypeEnumIsUnknown()
    {
        // Given: A forged enum value outside the closed dtype registry.
        ElementDType unknown = (ElementDType)int.MaxValue;

        // When: Every metadata access operation is prepared for the forged dtype.
        Action[] operations =
        [
            () => ElementDTypeContract.GetId(unknown),
            () => ElementDTypeContract.GetByteCount(unknown),
            () => ElementDTypeContract.GetStorageElementType(unknown),
        ];

        // Then: Invoking each shared contract operation rejects the unknown enum value.
        Assert.All(operations, operation => Assert.Throws<ArgumentOutOfRangeException>(operation));
    }
}
