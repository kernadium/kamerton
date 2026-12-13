using System;
using System.Buffers.Binary;
using System.Linq;
using System.Text;
using Kamerton.Contracts.Semantics;
using Xunit;

namespace Kamerton.TensorPack.Tests;

/// <summary>Verifies exact TensorPack v1 bytes and frozen registry rows.</summary>
public sealed class WhenTensorPackKnownAnswersAreProcessed
{
    private const string EmptySha256 = "716db4bc4e22d394eaffedb56e8bb9ec2140f8248a0284a89f9e24268410e863";

    private const string KnownSha256 = "24ab18829dbc0cdfb3f34ccf135909da6063de79dcffa454bc6428fddfaf6c01";

    private static readonly byte[] EmptyWire = Convert.FromHexString(
        "6b616d6572746f6e5f74706b0000000001000000000000004000000000000000"
    );

    private static readonly byte[] KnownWire = Convert.FromHexString(
        "6b616d6572746f6e5f74706b0000000001000000010000004000000000000000"
            + "010005010000000003000000000000000300000000000000de0758cb00000000"
            + "0300000000000000610000000000000000000000000000000000000000000000"
            + "0000000000000000000000000000000000000000000000000000000000000000"
            + "0001ff"
    );

    /// <summary>Verifies the independently derived one-record wire image.</summary>
    [Fact]
    public void ShouldMatchFrozenWireBytesWhenKnownTensorIsEncoded()
    {
        // Given: The independently derived one-record TensorPack value
        TensorPackRecord record = Record();

        // When: The record is encoded and decoded under the frozen digest
        byte[] encoded = TensorPackCodec.WriteTensorPack([record]);
        TensorPackRecord[] decoded = TensorPackCodec.ReadTensorPack(encoded, KnownSha256, Budget());

        // Then: Wire bytes, hash, reserved bytes, and round trip match the KAT
        Assert.Equal(KnownWire, encoded);
        Assert.Equal(KnownSha256, TensorPackCodec.HashTensorPack(encoded));
        Assert.Equal(new byte[55], encoded[73..128]);
        Assert.Equal(record, Assert.Single(decoded));
    }

    /// <summary>Verifies the rank-zero and zero-record canonical representations.</summary>
    [Fact]
    public void ShouldEncodeCanonicalBytesWhenPackIsEmptyOrTensorIsScalar()
    {
        // Given: An empty pack and a rank-zero binary64 record
        TensorPackRecord scalar = new("scalar", ElementDType.Binary64, [], new byte[8]);

        // When: Both canonical TensorPack forms are encoded
        byte[] empty = TensorPackCodec.WriteTensorPack([]);
        byte[] encodedScalar = TensorPackCodec.WriteTensorPack([scalar]);

        // Then: Empty and scalar headers carry their frozen representations
        Assert.Equal(EmptyWire, empty);
        Assert.Equal(EmptySha256, TensorPackCodec.HashTensorPack(empty));
        Assert.Empty(TensorPackCodec.ReadTensorPack(empty, EmptySha256, Budget()));
        Assert.Equal((byte)0, encodedScalar[35]);
        Assert.Equal((ulong)1, BinaryPrimitives.ReadUInt64LittleEndian(encodedScalar.AsSpan(40)));
    }

    /// <summary>Verifies artifact adapters can bind the exact protected format identity.</summary>
    [Fact]
    public void ShouldExposeExactContractIdentityWhenFormatIsQueried()
    {
        // Given: The protected TensorPack contract and media-type identities
        const string ExpectedContractId = "kamerton:tensorpack:1.0";
        const string ExpectedMediaType = "application/vnd.kamerton.tensorpack.v1";

        // When: Format identity constants are queried
        string contractId = TensorPackFormat.ContractId;
        string mediaType = TensorPackFormat.MediaType;

        // Then: Both constants match the exact version-one identities
        Assert.Equal(ExpectedContractId, contractId);
        Assert.Equal(ExpectedMediaType, mediaType);
    }

    /// <summary>Verifies the standard CRC-32/ISO-HDLC check sequence.</summary>
    [Fact]
    public void ShouldEmitFrozenIsoHdlcCrcWhenCheckSequenceIsEncoded()
    {
        // Given: A record containing the standard CRC check sequence
        TensorPackRecord record = Record(dimensions: [9], payload: "123456789"u8.ToArray());

        // When: The record is encoded into TensorPack bytes
        byte[] encoded = TensorPackCodec.WriteTensorPack([record]);

        // Then: The record header carries the frozen ISO-HDLC checksum
        Assert.Equal(0xCBF4_3926U, BinaryPrimitives.ReadUInt32LittleEndian(encoded.AsSpan(56)));
    }

    /// <summary>Verifies all eight frozen dtype codes and widths on the wire.</summary>
    [Theory]
    [InlineData((int)ElementDType.Binary32, (byte)1, 4, Label = "fp32")]
    [InlineData((int)ElementDType.Binary64, (byte)2, 8, Label = "fp64")]
    [InlineData((int)ElementDType.Binary16, (byte)3, 2, Label = "fp16")]
    [InlineData((int)ElementDType.BFloat16, (byte)4, 2, Label = "bf16")]
    [InlineData((int)ElementDType.Unsigned8, (byte)5, 1, Label = "uint8")]
    [InlineData((int)ElementDType.Signed8, (byte)6, 1, Label = "int8")]
    [InlineData((int)ElementDType.Unsigned32, (byte)7, 4, Label = "uint32")]
    [InlineData((int)ElementDType.Unsigned64, (byte)8, 8, Label = "uint64")]
    public void ShouldEmitExactCodeAndWidthWhenFrozenDTypeIsEncoded(
        int dtypeValue,
        byte expectedCode,
        int expectedByteCount
    )
    {
        // Given: A record using one frozen dtype and its exact payload width
        TensorPackRecord record = new("a", (ElementDType)dtypeValue, [2], new byte[expectedByteCount * 2]);

        // When: The record is encoded and decoded
        byte[] encoded = TensorPackCodec.WriteTensorPack([record]);
        TensorPackRecord[] decoded = TensorPackCodec.ReadTensorPack(
            encoded,
            TensorPackCodec.HashTensorPack(encoded),
            Budget()
        );

        // Then: Its dtype code, byte count, and round trip are exact
        Assert.Equal(expectedCode, encoded[34]);
        Assert.Equal(
            checked((ulong)expectedByteCount * 2),
            BinaryPrimitives.ReadUInt64LittleEndian(encoded.AsSpan(48))
        );
        Assert.Equal(record, Assert.Single(decoded));
    }

    /// <summary>Verifies physical record order is independent of caller order.</summary>
    [Fact]
    public void ShouldSortUnsignedUtf8NamesWhenRecordsArriveOutOfOrder()
    {
        // Given: Two records supplied in reverse canonical name order
        TensorPackRecord later = Record("blocks.1", [1], [1]);
        TensorPackRecord earlier = Record("blocks.0", [1], [0]);

        // When: The pack is encoded and decoded
        byte[] encoded = TensorPackCodec.WriteTensorPack([later, earlier]);
        TensorPackRecord[] decoded = TensorPackCodec.ReadTensorPack(
            encoded,
            TensorPackCodec.HashTensorPack(encoded),
            Budget()
        );

        // Then: Physical records follow unsigned UTF-8 name order
        Assert.Equal(["blocks.0", "blocks.1"], decoded.Select(record => record.Name));
    }

    /// <summary>Character and byte names obey the same ASCII segment transitions and keep their exact form.</summary>
    /// <param name="name">The tensor name the writer and the reader both admit.</param>
    [Theory]
    [InlineData("a", Label = "single-named-segment")]
    [InlineData("a0_", Label = "named-tail-digit-underscore")]
    [InlineData("blocks.0", Label = "numeric-later-segment")]
    [InlineData("blocks.00", Label = "leading-zero-numeric-segment")]
    [InlineData("blocks.007.weight_2", Label = "numeric-to-named-segment")]
    [InlineData("a.0.1", Label = "numeric-to-numeric-segment")]
    public void ShouldPreserveNameWhenCharacterAndByteInputsFollowTheGrammar(string name)
    {
        // Given: One admitted grammar case represented as characters and independently encoded UTF-8 bytes.
        byte[] encoded = Encoding.UTF8.GetBytes(name);

        // When: The writer admits the character form and the reader admits the byte form.
        byte[] writerName = TensorPackName.Encode(name);
        string readerName = TensorPackName.Decode(encoded);

        // Then: Both forms retain their exact name representation, including numeric leading zeros.
        Assert.Equal(encoded, writerName);
        Assert.Equal(name, readerName);
    }

    /// <summary>Character and byte names outside the ASCII segment transitions keep their exact errors.</summary>
    /// <param name="name">The tensor name the writer and the reader both refuse.</param>
    [Theory]
    [InlineData("0", Label = "numeric-first-segment")]
    [InlineData("_a", Label = "underscore-first-segment")]
    [InlineData("A", Label = "uppercase-first-segment")]
    [InlineData(".a", Label = "leading-separator")]
    [InlineData("a.", Label = "trailing-separator")]
    [InlineData("a.0.", Label = "trailing-separator-after-numeric-segment")]
    [InlineData("a..b", Label = "empty-later-segment")]
    [InlineData("a._b", Label = "underscore-later-start")]
    [InlineData("a.0b", Label = "named-tail-after-numeric-start")]
    [InlineData("a.0_", Label = "underscore-after-numeric-start")]
    [InlineData("a.b-1", Label = "punctuation-in-named-tail")]
    [InlineData("a.\u00e9", Label = "non-ascii-letter")]
    [InlineData("a.\u0661", Label = "non-ascii-digit")]
    public void ShouldRefuseNameWhenCharacterAndByteInputsBreakTheGrammar(string name)
    {
        // Given: One grammar edge represented as characters and independently encoded UTF-8 bytes.
        byte[] encoded = Encoding.UTF8.GetBytes(name);

        // When: The writer and the reader each refuse their form.
        TensorPackConfigurationException writerError = Assert.Throws<TensorPackConfigurationException>(() =>
            TensorPackName.Encode(name)
        );
        TensorPackFormatException readerError = Assert.Throws<TensorPackFormatException>(() =>
            TensorPackName.Decode(encoded)
        );

        // Then: The two existing domain-specific failures keep their exact grammar explanations.
        Assert.Equal("Tensor name is outside the canonical grammar.", writerError.Message);
        Assert.Equal("Tensor name is not strict UTF-8 with canonical grammar.", readerError.Message);
    }

    /// <summary>Name length guards retain the exact 512-byte bound and run before grammar admission.</summary>
    [Theory]
    [InlineData(0, false, Label = "empty-name")]
    [InlineData(1, true, Label = "minimum-name")]
    [InlineData(512, true, Label = "maximum-name")]
    [InlineData(513, false, Label = "over-maximum-name")]
    public void ShouldPreserveNameBoundsWhenCharacterAndByteLengthsReachLimits(int length, bool accepted)
    {
        // Given: A named ASCII segment whose code-unit and encoded byte lengths are equal.
        string name = new('a', length);
        byte[] encoded = Encoding.UTF8.GetBytes(name);
        // When: Both existing entry points inspect the boundary length.
        Exception? writerError = Xunit.Record.Exception(() => TensorPackName.Encode(name));
        Exception? readerError = Xunit.Record.Exception(() => TensorPackName.Decode(encoded));
        // Then: Only the exact admitted interval passes, with the same ordered failures outside it.
        if (accepted)
        {
            Assert.Null(writerError);
            Assert.Null(readerError);
        }
        else
        {
            Assert.Equal(
                "Tensor name is outside the canonical grammar.",
                Assert.IsType<TensorPackConfigurationException>(writerError).Message
            );
            Assert.Equal(
                "Tensor name byte count is invalid.",
                Assert.IsType<TensorPackFormatException>(readerError).Message
            );
        }
    }

    /// <summary>Malformed UTF-8 is still rejected by the byte grammar before the decoding fallback boundary.</summary>
    [Theory]
    [InlineData("80", Label = "isolated-continuation")]
    [InlineData("c080", Label = "overlong-code-unit")]
    [InlineData("ff", Label = "invalid-leading-byte")]
    public void ShouldKeepByteGrammarFailureWhenEncodedNameIsNotUtf8(string encodedHex)
    {
        // Given: A nonempty, bounded wire name with invalid UTF-8 code units.
        byte[] encoded = Convert.FromHexString(encodedHex);
        // When: The reader checks the exact original bytes before decoding a string.
        TensorPackFormatException error = Assert.Throws<TensorPackFormatException>(() =>
            TensorPackName.Decode(encoded)
        );
        // Then: The original grammar failure wins; no decoder fallback error is substituted.
        Assert.Equal("Tensor name is not strict UTF-8 with canonical grammar.", error.Message);
        Assert.Null(error.InnerException);
    }

    /// <summary>Unpaired UTF-16 surrogate code units remain grammar failures before writer encoding.</summary>
    [Theory]
    [InlineData(0xd800, Label = "unpaired-high-surrogate")]
    [InlineData(0xdc00, Label = "unpaired-low-surrogate")]
    public void ShouldKeepCharacterGrammarFailureWhenNameContainsUnpairedSurrogate(int codeUnit)
    {
        // Given: An otherwise valid named segment followed by one unpaired UTF-16 code unit.
        string name = "a" + (char)codeUnit;
        // When: The writer checks canonical grammar before asking strict UTF-8 to encode it.
        TensorPackConfigurationException error = Assert.Throws<TensorPackConfigurationException>(() =>
            TensorPackName.Encode(name)
        );
        // Then: The original grammar failure wins, rather than a wrapped encoder fallback.
        Assert.Equal("Tensor name is outside the canonical grammar.", error.Message);
        Assert.Null(error.InnerException);
    }

    /// <summary>A null character name keeps the original named argument failure before any grammar scan.</summary>
    [Fact]
    public void ShouldKeepNullBoundaryWhenCharacterNameIsAbsent()
    {
        // Given: No character name was supplied to the writer's name encoder.
        // When: The existing null boundary is evaluated before length or grammar.
        ArgumentNullException error = Assert.Throws<ArgumentNullException>(() => TensorPackName.Encode(null!));
        // Then: The original argument name is retained.
        Assert.Equal("name", error.ParamName);
    }

    private static TensorPackResourceBudget Budget()
    {
        return new TensorPackResourceBudget(1UL << 20, 64, 1UL << 18);
    }

    private static TensorPackRecord Record(string name = "a", ulong[]? dimensions = null, byte[]? payload = null)
    {
        return new TensorPackRecord(name, ElementDType.Unsigned8, dimensions ?? [3], payload ?? [0, 1, 255]);
    }
}
