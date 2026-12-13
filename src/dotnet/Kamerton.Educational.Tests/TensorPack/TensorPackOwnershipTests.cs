using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.TensorPack;

/// <summary>Verifies TensorPack value ownership and complete named reads.</summary>
public sealed class WhenTensorPackValuesCrossTheCodecBoundary
{
    /// <summary>Verifies mutable constructor inputs cannot alter an admitted record.</summary>
    [Fact]
    public void ShouldRetainOwnedValueWhenRecordInputsAreMutatedAfterConstruction()
    {
        // Given: A record constructed from mutable dimension and payload arrays
        ulong[] dimensions = [3];
        byte[] payload = [0, 1, 255];
        TensorPackRecord record = new("a", ElementDType.Unsigned8, dimensions, payload);

        // When: The caller mutates both arrays before encoding the record
        dimensions[0] = 1;
        payload[0] = 99;
        byte[] encoded = TensorPackCodec.WriteTensorPack([record]);

        // Then: The record and wire payload retain their owned original values
        Assert.Equal([3UL], record.Dimensions.ToArray());
        Assert.Equal([0, 1, 255], record.Payload.ToArray());
        Assert.Equal(0, encoded[128]);
    }

    /// <summary>Verifies decoded values do not alias the caller's mutable file buffer.</summary>
    [Fact]
    public void ShouldRetainOwnedPayloadWhenAuthenticatedInputBufferChangesAfterRead()
    {
        // Given: Records decoded from an authenticated mutable input buffer
        TensorPackRecord record = Record("a", 7);
        byte[] encoded = TensorPackCodec.WriteTensorPack([record]);
        TensorPackRecord[] decoded = TensorPackCodec.ReadTensorPack(
            encoded,
            TensorPackCodec.HashTensorPack(encoded),
            Budget()
        );

        // When: The caller mutates the source buffer after decoding
        encoded[^1] = 99;

        // Then: The decoded payload retains its independently owned bytes
        Assert.Equal((byte)7, Assert.Single(decoded).Payload[0]);
    }

    /// <summary>Verifies TensorPack never applies a numerical nonfinite policy to payload bits.</summary>
    [Fact]
    public void ShouldPreserveExactPayloadBitsWhenNonfiniteFloatingValuesRoundTrip()
    {
        // Given: Opaque binary32 payload bits for zero, infinities, and NaN
        // contract: TENSORPACK-001 makes floating payloads opaque; these rows witness
        // signed zero, infinities, and a deliberately noncanonical NaN payload.
        byte[] payload = Convert.FromHexString(
            "00000080" // negative zero
                + "0000807f" // positive infinity
                + "000080ff" // negative infinity
                + "3412c07f"
        ); // NaN with a noncanonical payload
        TensorPackRecord record = new("a", ElementDType.Binary32, [4], payload);

        // When: The payload is encoded and decoded through TensorPack
        byte[] encoded = TensorPackCodec.WriteTensorPack([record]);
        TensorPackRecord[] decoded = TensorPackCodec.ReadTensorPack(
            encoded,
            TensorPackCodec.HashTensorPack(encoded),
            Budget()
        );

        // Then: Every nonfinite and signed-zero bit is preserved exactly
        Assert.Equal(payload, Assert.Single(decoded).Payload.ToArray());
    }

    /// <summary>Verifies a named read validates corruption in every unrequested payload.</summary>
    [Fact]
    public void ShouldRefuseCorruptionInUnrequestedPayloadWhenNamedRecordIsRead()
    {
        // Given: A pack whose unrequested record has a corrupted payload
        TensorPackRecord requested = Record("a", 0);
        TensorPackRecord other = Record("b", 1);
        byte[] corrupted = TensorPackCodec.WriteTensorPack([requested, other]);
        corrupted[^1] ^= 1;

        // When: A named read requests the preceding valid record
        void Read()
        {
            _ = TensorPackCodec.ReadTensorPackRecord(
                corrupted,
                "a",
                TensorPackCodec.HashTensorPack(corrupted),
                Budget()
            );
        }

        // Then: Complete-pack validation reports the unrequested CRC failure
        TensorPackFormatException error = Assert.Throws<TensorPackFormatException>(Read);
        Assert.Contains("CRC", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies absence is reported only after the complete pack validates.</summary>
    [Fact]
    public void ShouldReportAbsenceAfterCompleteValidationWhenRequestedNameIsMissing()
    {
        // Given: A valid pack that omits the requested record name
        byte[] encoded = TensorPackCodec.WriteTensorPack([Record("a", 0)]);

        // When: A named read validates and searches the complete pack
        void Read()
        {
            _ = TensorPackCodec.ReadTensorPackRecord(
                encoded,
                "missing",
                TensorPackCodec.HashTensorPack(encoded),
                Budget()
            );
        }

        // Then: The read reports the requested name as absent
        Assert.Throws<KeyNotFoundException>(Read);
    }

    /// <summary>Verifies duplicate records cannot be hidden by canonical sorting.</summary>
    [Fact]
    public void ShouldRejectCollectionWhenTensorNamesAreDuplicate()
    {
        // Given: Two records with the same canonical tensor name
        TensorPackRecord first = Record("a", 0);
        TensorPackRecord second = Record("a", 1);

        // When: The writer attempts to sort and encode the collection
        void Encode()
        {
            _ = TensorPackCodec.WriteTensorPack([first, second]);
        }

        // Then: Encoding rejects the duplicate record names
        Assert.Throws<TensorPackConfigurationException>(Encode);
    }

    /// <summary>Verifies names, shape, and payload must already be canonical before writing.</summary>
    [Theory]
    [InlineData("", 1UL, 1, Label = "empty-name")]
    [InlineData("A", 1UL, 1, Label = "uppercase-name")]
    [InlineData("a..b", 1UL, 1, Label = "empty-segment")]
    [InlineData("a.0b", 1UL, 1, Label = "mixed-numeric-segment")]
    [InlineData("a", 0UL, 0, Label = "zero-dimension")]
    [InlineData("a", 2UL, 1, Label = "payload-count")]
    public void ShouldRejectRecordWhenWriterValueIsNoncanonical(string name, ulong dimension, int payloadByteCount)
    {
        // Given: A record value with a noncanonical name, shape, or payload extent
        byte[] payload = new byte[payloadByteCount];

        // When: The TensorPack record is constructed
        void Construct()
        {
            _ = new TensorPackRecord(name, ElementDType.Unsigned8, [dimension], payload);
        }

        // Then: Construction rejects the noncanonical writer value
        Assert.Throws<TensorPackConfigurationException>(Construct);
    }

    private static TensorPackResourceBudget Budget()
    {
        return new TensorPackResourceBudget(1UL << 20, 64, 1UL << 18);
    }

    private static TensorPackRecord Record(string name, byte value)
    {
        return new TensorPackRecord(name, ElementDType.Unsigned8, [1], [value]);
    }
}
