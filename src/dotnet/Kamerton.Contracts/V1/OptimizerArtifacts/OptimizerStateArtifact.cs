using System;
using System.Buffers;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Exact identity of one nonempty contained optimizer-state payload.</summary>
internal sealed record PayloadIdentity
{
    internal PayloadIdentity(ulong byteCount, string sha256)
    {
        if (byteCount == 0)
        {
            throw new OptimizerException("Payload byte count must be a positive integer.");
        }

        ByteCount = byteCount;
        Sha256 = OptimizerStateArtifactCodec.RequireSha256(sha256, "Payload");
    }

    internal ulong ByteCount { get; }

    internal string Sha256 { get; }

    internal static PayloadIdentity Create(ReadOnlySpan<byte> payload)
    {
        return payload.IsEmpty
            ? throw new OptimizerException("Contained payload must be nonempty exact bytes.")
            : new PayloadIdentity((ulong)payload.Length, Convert.ToHexStringLower(SHA256.HashData(payload)));
    }
}

/// <summary>Closed outer identity for one authenticated OPT-STATE-001 snapshot.</summary>
internal sealed record OptimizerStateArtifact
{
    internal OptimizerStateArtifact(
        string configurationSha256,
        OptimizerStateCompatibility optimizerStateCompatibility,
        OptimizerVariant optimizerVariant,
        string parameterGenerationId,
        PayloadIdentity stateTensorPack,
        PayloadIdentity neuronResetGenerationLedger
    )
    {
        ConfigurationSha256 = OptimizerStateArtifactCodec.RequireSha256(configurationSha256, "Configuration");
        OptimizerStateCompatibility = optimizerStateCompatibility
            ?? throw new OptimizerException("Optimizer-state compatibility is missing.");
        if (optimizerStateCompatibility.OptimizerVariant != optimizerVariant)
        {
            throw new OptimizerException("Optimizer-state compatibility variant disagrees with descriptor.");
        }
        _ = OptimizerStateArtifactCodec.GetVariantId(optimizerVariant);
        OptimizerVariant = optimizerVariant;
        ParameterGenerationId = OptimizerStateArtifactCodec.RequireSha256(
            parameterGenerationId,
            "Parameter generation identity"
        );
        StateTensorPack = stateTensorPack
            ?? throw new OptimizerException("State TensorPack must use its exact payload identity.");
        NeuronResetGenerationLedger = neuronResetGenerationLedger
            ?? throw new OptimizerException("Neuron reset generation ledger must use its exact payload identity.");
    }

    internal string ConfigurationSha256 { get; }

    internal OptimizerStateCompatibility OptimizerStateCompatibility { get; }

    internal OptimizerVariant OptimizerVariant { get; }

    internal string ParameterGenerationId { get; }

    internal PayloadIdentity NeuronResetGenerationLedger { get; }

    internal PayloadIdentity StateTensorPack { get; }
}

/// <summary>Strict RFC 8785 codec for the outer optimizer-state descriptor.</summary>
internal static partial class OptimizerStateArtifactCodec
{
    internal const string ContractId = "kamerton:optimizer_state:1.0";

    // Contract: OPT-STATE-001 defines the maximal 707-byte projection and its digest.
    internal const ulong MaximumDescriptorByteCount = 1404;

    // Derived: OPT-STATE-001 variant_dispatch.bounded_load takes the largest per-variant bound.
    internal static readonly ulong MaximumBufferedDescriptorByteCount = RegisteredDescriptorMaximum([
        MaximumDescriptorFor(OptimizerVariant.AdamW32),
        MaximumDescriptorFor(OptimizerVariant.HybridBlockwiseAdamW8Bit),
        MaximumDescriptorFor(OptimizerVariant.MuonHybrid32),
        MaximumDescriptorFor(OptimizerVariant.MuonHybridBlockwise8Bit),
    ]);

    internal static ulong MaximumDescriptorFor(OptimizerVariant variant) =>
        variant switch
        {
            OptimizerVariant.MuonHybrid32 => 1487,
            OptimizerVariant.MuonHybridBlockwise8Bit => 1515,
            OptimizerVariant.AdamW32 or OptimizerVariant.HybridBlockwiseAdamW8Bit => MaximumDescriptorByteCount,
            _ => throw new OptimizerException("Optimizer variant is outside the descriptor registry."),
        };

    internal static ulong RegisteredDescriptorMaximum(ReadOnlySpan<ulong> limits)
    {
        if (limits.IsEmpty)
        {
            throw new OptimizerException("Descriptor limit registry must be nonempty.");
        }
        ulong maximum = 0;
        foreach (ulong limit in limits)
        {
            if (limit == 0)
            {
                throw new OptimizerException("Descriptor limit must be positive.");
            }
            maximum = Math.Max(maximum, limit);
        }
        return maximum;
    }

    private const int TopLevelFieldCount = 8;
    private const int PayloadFieldCount = 2;

    internal static OptimizerStateArtifact Decode(
        ReadOnlySpan<byte> payload,
        ulong expectedByteCount,
        string expectedSha256
    )
    {
        if (expectedByteCount == 0 || expectedByteCount > MaximumBufferedDescriptorByteCount)
        {
            throw new OptimizerException(
                $"Expected optimizer state artifact byte count must be positive and in [1,{MaximumBufferedDescriptorByteCount}]."
            );
        }

        string checkedSha256 = RequireSha256(expectedSha256, "Expected optimizer state artifact");
        if ((ulong)payload.Length > MaximumBufferedDescriptorByteCount || (ulong)payload.Length != expectedByteCount)
        {
            throw new OptimizerException("Optimizer state artifact byte count mismatch.");
        }

        byte[] capturedPayload = payload.ToArray();
        byte[] expectedDigest = Convert.FromHexString(checkedSha256);
        byte[] observedDigest = SHA256.HashData(capturedPayload);
        if (!CryptographicOperations.FixedTimeEquals(expectedDigest, observedDigest))
        {
            throw new OptimizerException("Optimizer state artifact SHA-256 mismatch.");
        }

        OptimizerStateArtifact artifact = ParseArtifact(capturedPayload);
        if ((ulong)capturedPayload.Length > MaximumDescriptorFor(artifact.OptimizerVariant))
        {
            throw new OptimizerException(
                $"Expected optimizer state artifact byte count must be positive and in [1,{MaximumDescriptorFor(artifact.OptimizerVariant)}]."
            );
        }
        RequireCanonicalJson(capturedPayload);
        return capturedPayload.AsSpan().SequenceEqual(Encode(artifact))
            ? artifact
            : throw new OptimizerException("Optimizer state artifact disagrees with its typed values.");
    }

    internal static byte[] Encode(OptimizerStateArtifact? artifact)
    {
        OptimizerStateArtifact exactArtifact = artifact
            ?? throw new OptimizerException("Optimizer state artifact must use its exact type.");

        ArrayBufferWriter<byte> buffer = new();
        using (Utf8JsonWriter writer = new(buffer))
        {
            writer.WriteStartObject();
            writer.WriteString("configuration_sha256", exactArtifact.ConfigurationSha256);
            writer.WriteString("contract_id", ContractId);
            writer.WritePropertyName("optimizer_state_compatibility");
            exactArtifact.OptimizerStateCompatibility.Write(writer);
            writer.WriteString(
                "optimizer_state_compatibility_sha256",
                exactArtifact.OptimizerStateCompatibility.ComputeSha256()
            );
            writer.WriteString("optimizer_variant", GetVariantId(exactArtifact.OptimizerVariant));
            writer.WriteString("parameter_generation_id", exactArtifact.ParameterGenerationId);
            WritePayloadIdentity(writer, "neuron_reset_generation_ledger", exactArtifact.NeuronResetGenerationLedger);
            WritePayloadIdentity(writer, "state_tensorpack", exactArtifact.StateTensorPack);
            writer.WriteEndObject();
        }

        try
        {
            byte[] payload = ProtocolJson.Canonicalize(buffer.WrittenSpan);
            return (ulong)payload.Length <= MaximumDescriptorFor(exactArtifact.OptimizerVariant)
                ? payload
                : throw new OptimizerException(
                    "Optimizer state artifact exceeds its selected variant descriptor bound."
                );
        }
        catch (JsonException error)
        {
            throw new OptimizerException("Optimizer state artifact cannot be represented as RFC 8785 JSON.", error);
        }
    }

    internal static string Hash(ReadOnlySpan<byte> payload)
    {
        return Convert.ToHexStringLower(SHA256.HashData(payload));
    }

    internal static string GetVariantId(OptimizerVariant optimizerVariant)
    {
        try
        {
            return OptimizerVariantContract.GetId(optimizerVariant);
        }
        catch (OptimizerConfigurationException error)
        {
            throw new OptimizerException("Optimizer variant is outside OPT-STATE-001.", error);
        }
    }

    internal static string RequireSha256(string? value, string role)
    {
        string candidate = value ?? throw new OptimizerException($"{role} must be lowercase SHA-256.");
        return HexDigestFormat.IsLowerSha256(candidate)
            ? candidate
            : throw new OptimizerException($"{role} must be lowercase SHA-256.");
    }

    private static void RequireCanonicalJson(byte[] payload)
    {
        byte[] canonical;
        try
        {
            canonical = ProtocolJson.Canonicalize(payload);
        }
        catch (JsonException error)
        {
            throw new OptimizerException("Optimizer state artifact must be strict UTF-8 JSON.", error);
        }

        if (!payload.AsSpan().SequenceEqual(canonical))
        {
            throw new OptimizerException("Optimizer state artifact must be canonical RFC 8785 JSON.");
        }
    }

    private static void RequireClosedObject(
        JsonElement value,
        int expectedFieldCount,
        Func<string, bool> isExpectedField,
        string role
    )
    {
        if (value.ValueKind != JsonValueKind.Object)
        {
            throw new OptimizerException($"{role} fields are incomplete or unknown.");
        }

        int observedFieldCount = 0;
        foreach (JsonProperty property in value.EnumerateObject())
        {
            observedFieldCount++;
            if (!isExpectedField(property.Name))
            {
                throw new OptimizerException($"{role} fields are incomplete or unknown.");
            }
        }

        if (observedFieldCount != expectedFieldCount)
        {
            throw new OptimizerException($"{role} fields are incomplete or unknown.");
        }
    }

    private static string RequireString(JsonElement owner, string name, string role)
    {
        JsonElement value = owner.GetProperty(name);
        return value.ValueKind == JsonValueKind.String
            ? value.GetString() ?? throw new OptimizerException($"{role} must be a string.")
            : throw new OptimizerException($"{role} must be a string.");
    }

    private static OptimizerVariant ParseVariant(string value)
    {
        try
        {
            return OptimizerVariantContract.ParseId(value);
        }
        catch (OptimizerConfigurationException error)
        {
            throw new OptimizerException("Optimizer variant is outside OPT-STATE-001.", error);
        }
    }

    private static bool HasCanonicalPositiveDecimalGrammar(string value)
    {
        if (value.Length == 0 || value[0] == '0')
        {
            return false;
        }

        foreach (char character in value)
        {
            if (character is < '0' or > '9')
            {
                return false;
            }
        }

        return true;
    }

    private static bool IsPayloadField(string name)
    {
        return name is "byte_count" or "sha256";
    }

    private static bool IsTopLevelField(string name)
    {
        return name
            is "configuration_sha256"
                or "contract_id"
                or "optimizer_state_compatibility"
                or "optimizer_state_compatibility_sha256"
                or "optimizer_variant"
                or "parameter_generation_id"
                or "neuron_reset_generation_ledger"
                or "state_tensorpack";
    }

    private static void WritePayloadIdentity(Utf8JsonWriter writer, string propertyName, PayloadIdentity identity)
    {
        writer.WritePropertyName(propertyName);
        writer.WriteStartObject();
        writer.WriteString("byte_count", identity.ByteCount.ToString(CultureInfo.InvariantCulture));
        writer.WriteString("sha256", identity.Sha256);
        writer.WriteEndObject();
    }
}
