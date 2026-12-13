using System;
using System.Buffers.Binary;
using Kamerton.Contracts.Semantics;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.TensorPack;

/// <summary>Verifies fail-closed TensorPack parsing and authentication.</summary>
public sealed class WhenAuthenticatedTensorPackBytesAreInvalid
{
    private static readonly byte[] KnownWire = Convert.FromHexString(
        "6b616d6572746f6e5f74706b0000000001000000010000004000000000000000"
            + "010005010000000003000000000000000300000000000000de0758cb00000000"
            + "0300000000000000610000000000000000000000000000000000000000000000"
            + "0000000000000000000000000000000000000000000000000000000000000000"
            + "0001ff"
    );

    /// <summary>Verifies every adjacent field mutation is rejected after whole-file authentication.</summary>
    [Theory]
    [InlineData(0, "58", Label = "magic")]
    [InlineData(12, "01", Label = "magic-padding-0")]
    [InlineData(13, "01", Label = "magic-padding-1")]
    [InlineData(14, "01", Label = "magic-padding-2")]
    [InlineData(15, "01", Label = "magic-padding-3")]
    [InlineData(16, "0200", Label = "major-version")]
    [InlineData(18, "0100", Label = "minor-version")]
    [InlineData(20, "00000000", Label = "zero-declared-tensors")]
    [InlineData(20, "02000000", Label = "two-declared-tensors")]
    [InlineData(24, "20000000", Label = "alignment")]
    [InlineData(28, "01000000", Label = "file-flags")]
    [InlineData(32, "0000", Label = "empty-name")]
    [InlineData(32, "0102", Label = "overlong-name")]
    [InlineData(34, "09", Label = "dtype")]
    [InlineData(35, "09", Label = "rank")]
    [InlineData(36, "01000000", Label = "record-flags")]
    [InlineData(40, "0400000000000000", Label = "element-count")]
    [InlineData(48, "0400000000000000", Label = "payload-count")]
    [InlineData(56, "00000000", Label = "payload-crc")]
    [InlineData(60, "01000000", Label = "reserved")]
    [InlineData(64, "0000000000000000", Label = "zero-dimension")]
    [InlineData(72, "41", Label = "name-grammar")]
    [InlineData(72, "ff", Label = "name-utf8")]
    [InlineData(73, "01", Label = "padding")]
    [InlineData(128, "01", Label = "payload")]
    public void ShouldRefuseNoncanonicalRecordWhenAuthenticatedFieldMutates(int offset, string replacementHex)
    {
        // Given: A known pack with one field mutated and re-authenticated
        byte[] mutated = (byte[])KnownWire.Clone();
        Convert.FromHexString(replacementHex).CopyTo(mutated, offset);
        string authenticatedMutationSha = TensorPackCodec.HashTensorPack(mutated);

        // When: The codec parses the authenticated mutation
        void Decode()
        {
            _ = TensorPackCodec.ReadTensorPack(mutated, authenticatedMutationSha, Budget());
        }

        // Then: Parsing rejects every adjacent noncanonical field value
        Assert.Throws<TensorPackFormatException>(Decode);
    }

    /// <summary>Verifies truncation and undeclared trailing data never parse as a shorter pack.</summary>
    [Theory]
    [InlineData("truncated-header", Label = "truncated-header")]
    [InlineData("truncated-payload", Label = "truncated-payload")]
    [InlineData("trailing-byte", Label = "trailing-byte")]
    public void ShouldRefuseFileStructureWhenBytesAreTruncatedOrTrailing(string mutation)
    {
        // Given: A known pack truncated at a boundary or extended by trailing data
        byte[] mutated = mutation switch
        {
            "truncated-header" => KnownWire[..20],
            "truncated-payload" => KnownWire[..^1],
            "trailing-byte" => [.. KnownWire, 0],
            _ => throw new ArgumentOutOfRangeException(nameof(mutation)),
        };

        // When: The codec parses the mutated complete-file structure
        void Decode()
        {
            _ = TensorPackCodec.ReadTensorPack(mutated, TensorPackCodec.HashTensorPack(mutated), Budget());
        }

        // Then: Parsing rejects truncation and undeclared trailing bytes
        Assert.Throws<TensorPackFormatException>(Decode);
    }

    /// <summary>Verifies the external complete-file digest is checked before parsing.</summary>
    [Fact]
    public void ShouldRefuseCompleteFileWhenSha256DoesNotMatch()
    {
        // Given: Structurally malformed bytes paired with an incorrect file digest
        const string WrongSha256 = "0000000000000000000000000000000000000000000000000000000000000000";
        byte[] structurallyMalformed = (byte[])KnownWire.Clone();
        structurallyMalformed[0] ^= byte.MaxValue;

        // When: The codec authenticates the file before parsing it
        void Decode()
        {
            _ = TensorPackCodec.ReadTensorPack(structurallyMalformed, WrongSha256, Budget());
        }

        // Then: The reported failure is the external SHA-256 mismatch
        TensorPackFormatException error = Assert.Throws<TensorPackFormatException>(Decode);
        Assert.Contains("SHA-256", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies authentication configuration accepts only lowercase canonical hex.</summary>
    [Fact]
    public void ShouldRejectDigestConfigurationWhenSha256IsNotLowercaseHex()
    {
        // Given: A correct digest rendered with uppercase hexadecimal digits
        string uppercaseSha256 = TensorPackCodec.HashTensorPack(KnownWire).ToUpperInvariant();

        // When: The codec validates the authentication configuration
        void Decode()
        {
            _ = TensorPackCodec.ReadTensorPack(KnownWire, uppercaseSha256, Budget());
        }

        // Then: It rejects the noncanonical digest spelling
        Assert.Throws<TensorPackConfigurationException>(Decode);
    }

    /// <summary>Verifies strict ascending unsigned UTF-8 order and uniqueness.</summary>
    [Theory]
    [InlineData("descending", (byte)'z', Label = "descending")]
    [InlineData("duplicate", (byte)'a', Label = "duplicate")]
    public void ShouldRefuseNameOrderWhenAuthenticatedNamesAreNotAscending(string mutation, byte replacement)
    {
        // Given: A two-record pack mutated to duplicate or descend by name
        TensorPackRecord first = Record("a", 0);
        TensorPackRecord second = Record("b", 1);
        byte[] mutated = TensorPackCodec.WriteTensorPack([first, second]);
        int nameOffset = mutation == "descending" ? 72 : 169;
        mutated[nameOffset] = replacement;

        // When: The codec validates authenticated physical record order
        void Decode()
        {
            _ = TensorPackCodec.ReadTensorPack(mutated, TensorPackCodec.HashTensorPack(mutated), Budget());
        }

        // Then: It rejects names that are not strictly ascending and unique
        TensorPackFormatException error = Assert.Throws<TensorPackFormatException>(Decode);
        Assert.Contains("ascending", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies dtype-width multiplication cannot wrap the declared payload count.</summary>
    [Fact]
    public void ShouldRefusePayloadCountWhenDTypeWidthMultiplicationOverflows()
    {
        // Given: An authenticated record whose dtype width times count overflows
        byte[] mutated = (byte[])KnownWire.Clone();
        mutated[34] = 8;
        BinaryPrimitives.WriteUInt64LittleEndian(mutated.AsSpan(40), ulong.MaxValue);
        BinaryPrimitives.WriteUInt64LittleEndian(mutated.AsSpan(64), ulong.MaxValue);

        // When: The codec validates the declared payload extent
        void Decode()
        {
            _ = TensorPackCodec.ReadTensorPack(mutated, TensorPackCodec.HashTensorPack(mutated), Budget());
        }

        // Then: It rejects the overflowing payload-count calculation
        Assert.Throws<TensorPackFormatException>(Decode);
    }

    /// <summary>Verifies an unknown authenticated dtype code cannot acquire an identity.</summary>
    [Fact]
    public void ShouldRefuseDTypeWhenAuthenticatedWireCodeIsUnknown()
    {
        // Given: An otherwise canonical record carrying a code outside TensorPack v1.
        byte[] mutated = (byte[])KnownWire.Clone();
        mutated[34] = byte.MaxValue;

        // When: The codec resolves the authenticated record header.
        void Decode()
        {
            _ = TensorPackCodec.ReadTensorPack(mutated, TensorPackCodec.HashTensorPack(mutated), Budget());
        }

        // Then: TensorPack rejects the unknown wire value before reading its payload.
        TensorPackFormatException error = Assert.Throws<TensorPackFormatException>(Decode);
        Assert.Contains("dtype code is unknown", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies multiplying multiple dimensions cannot wrap element count.</summary>
    [Fact]
    public void ShouldRefuseElementCountWhenShapeProductOverflows()
    {
        // Given: An authenticated rank-two record with overflowing dimensions
        TensorPackRecord record = new("a", ElementDType.Unsigned8, [1, 1], [0]);
        byte[] mutated = TensorPackCodec.WriteTensorPack([record]);
        BinaryPrimitives.WriteUInt64LittleEndian(mutated.AsSpan(64), ulong.MaxValue);
        BinaryPrimitives.WriteUInt64LittleEndian(mutated.AsSpan(72), 2);

        // When: The codec computes the declared shape product
        void Decode()
        {
            _ = TensorPackCodec.ReadTensorPack(mutated, TensorPackCodec.HashTensorPack(mutated), Budget());
        }

        // Then: It rejects the overflowing element count
        Assert.Throws<TensorPackFormatException>(Decode);
    }

    private static TensorPackResourceBudget Budget()
    {
        return new TensorPackResourceBudget(1UL << 20, 64, 1UL << 18);
    }

    private static TensorPackRecord Record(string name, byte payload)
    {
        return new TensorPackRecord(name, ElementDType.Unsigned8, [1], [payload]);
    }
}
