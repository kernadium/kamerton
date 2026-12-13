using System.Buffers;
using System.Collections.Generic;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;
using Xunit;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Verifies the unchanged common evidence bytes without observing an engine.</summary>
public sealed class CapabilityEvidenceDtoJsonTests
{
    /// <summary>Proves all Boolean combinations retain the specified field and row order.</summary>
    [Theory]
    [InlineData(false, false, false, Label = "absent-no-library-no-matrix")]
    [InlineData(false, false, true, Label = "absent-no-library-matrix")]
    [InlineData(false, true, false, Label = "absent-library-no-matrix")]
    [InlineData(false, true, true, Label = "absent-library-matrix")]
    [InlineData(true, false, false, Label = "present-no-library-no-matrix")]
    [InlineData(true, false, true, Label = "present-no-library-matrix")]
    [InlineData(true, true, false, Label = "present-library-no-matrix")]
    [InlineData(true, true, true, Label = "present-library-matrix")]
    public void ShouldPreserveExactBytesWhenBooleanRowsAreWritten(
        bool typePresent,
        bool libraryAccelerated,
        bool nativeMatrixCore
    )
    {
        // Given: Retained identities and independent Boolean DTO values in supplied row order
        DtypeCapabilityRow[] rows =
        [
            new("fp32", typePresent, libraryAccelerated, nativeMatrixCore),
            new("bf16", !typePresent, !libraryAccelerated, !nativeMatrixCore),
        ];
        string expectedText =
            "{\"device_key\":{\"backend_id\":\"backend\",\"device_id\":\"device\","
            + "\"engine_id\":\"engine\",\"provider_id\":\"provider\","
            + "\"target_identity\":{\"scheme\":\"dotnet_rid\",\"value\":\"retained-runtime-rid\"}},"
            + "\"dtype_predicates\":["
            + ExpectedRow("fp32", typePresent, libraryAccelerated, nativeMatrixCore)
            + ","
            + ExpectedRow("bf16", !typePresent, !libraryAccelerated, !nativeMatrixCore)
            + "]}";
        byte[] expected = Encoding.UTF8.GetBytes(expectedText);

        // When: Only Contracts DTOs are rendered through the common evidence writer
        byte[] actual = Serialize(rows);

        // Then: Raw and canonical bytes match the expected wire bytes
        Assert.Equal(expected, actual);
        Assert.Equal(expected, ProtocolJson.Canonicalize(actual));
    }

    /// <summary>Proves DTO serialization preserves missing proof without making a Boolean claim.</summary>
    [Theory]
    [InlineData("type_present", Label = "unknown-type")]
    [InlineData("library_accelerated", Label = "unknown-library")]
    [InlineData("native_matrix_core_on_this_device", Label = "unknown-matrix")]
    public void ShouldPreserveUnknownWhenEvidenceRowContainsNotClaimed(string unknownField)
    {
        // Given: Exactly one unknown answer among otherwise proven Boolean values
        DtypeCapabilityRow row = new(
            "bf16",
            unknownField == "type_present" ? CapabilityAnswer.NotClaimed : true,
            unknownField == "library_accelerated" ? CapabilityAnswer.NotClaimed : true,
            unknownField == "native_matrix_core_on_this_device" ? CapabilityAnswer.NotClaimed : true
        );

        // When: The immutable DTO is rendered without any engine decision in the writer
        byte[] payload = Serialize([row]);
        using JsonDocument document = JsonDocument.Parse(payload);

        // Then: The absent answer stays the literal not_claimed, not a fabricated Boolean
        Assert.Equal(
            "not_claimed",
            document.RootElement.GetProperty("dtype_predicates")[0].GetProperty(unknownField).GetString()
        );
        Assert.Equal(payload, ProtocolJson.Canonicalize(payload));
    }

    private static byte[] Serialize(IReadOnlyList<DtypeCapabilityRow> rows)
    {
        CapabilityDeviceKey key = new(
            "engine",
            "backend",
            "provider",
            "device",
            new TargetIdentity("dotnet_rid", "retained-runtime-rid")
        );
        ArrayBufferWriter<byte> buffer = new();
        using (Utf8JsonWriter writer = new(buffer))
        {
            writer.WriteStartObject();
            CapabilityEvidenceDtoJson.WriteDeviceKey(writer, key);
            CapabilityEvidenceDtoJson.WriteDtypePredicates(writer, rows);
            writer.WriteEndObject();
        }

        return buffer.WrittenSpan.ToArray();
    }

    private static string ExpectedRow(string dtype, bool present, bool accelerated, bool native)
    {
        return "{\"dtype\":\""
            + dtype
            + "\",\"library_accelerated\":"
            + BooleanText(accelerated)
            + ",\"native_matrix_core_on_this_device\":"
            + BooleanText(native)
            + ",\"type_present\":"
            + BooleanText(present)
            + "}";
    }

    private static string BooleanText(bool value)
    {
        return value ? "true" : "false";
    }
}
