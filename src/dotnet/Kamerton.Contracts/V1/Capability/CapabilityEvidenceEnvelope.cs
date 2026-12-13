using System;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;

namespace Kamerton.Contracts.V1.Capability;

/// <summary>Canonical JSON, artifact digest, and device-key DTO envelope checks for capability evidence.</summary>
internal static class CapabilityEvidenceEnvelope
{
    internal static JsonDocument ParseCanonical(ReadOnlySpan<byte> evidenceBytes, ArtifactReference artifact)
    {
        ArgumentNullException.ThrowIfNull(artifact);
        byte[] canonical = ProtocolJson.Canonicalize(evidenceBytes);
        Require(evidenceBytes.SequenceEqual(canonical), "Capability evidence is not canonical JSON.");
        Require(
            string.Equals(
                artifact.ByteCount,
                evidenceBytes.Length.ToString(CultureInfo.InvariantCulture),
                StringComparison.Ordinal
            ),
            "Capability evidence byte count does not match its output reference."
        );
        Require(
            string.Equals(
                artifact.Sha256,
                Convert.ToHexStringLower(SHA256.HashData(evidenceBytes)),
                StringComparison.Ordinal
            ),
            "Capability evidence digest does not match its output reference."
        );
        return JsonDocument.Parse(canonical);
    }

    internal static void VerifyDeviceKeyFields(JsonElement evidence, CapabilityDeviceRow device)
    {
        CapabilityEvidenceDtoAddressing.RequireField(evidence, "engine_id", device.EngineId);
        CapabilityEvidenceDtoAddressing.RequireField(evidence, "backend_id", device.BackendId);
        CapabilityEvidenceDtoAddressing.RequireField(evidence, "provider_id", device.ProviderId);
        CapabilityEvidenceDtoAddressing.RequireField(evidence, "device_id", device.DeviceId);
        JsonElement target = evidence.GetProperty("target_identity");
        CapabilityEvidenceDtoAddressing.RequireField(target, "scheme", device.TargetIdentity.Scheme);
        CapabilityEvidenceDtoAddressing.RequireField(target, "value", device.TargetIdentity.Value);
    }

    internal static void Require(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }
}
