using System;
using System.Globalization;
using System.Text.Json;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

// Size-budget split: stored descriptor/projection parsing remains part of the same codec.
internal static partial class OptimizerStateArtifactCodec
{
    private static OptimizerStateArtifact ParseArtifact(byte[] payload)
    {
        try
        {
            using JsonDocument parsed = JsonDocument.Parse(payload);
            JsonElement document = parsed.RootElement;
            RequireClosedObject(document, TopLevelFieldCount, IsTopLevelField, "artifact");
            string contractId = RequireString(document, "contract_id", "Contract identity");
            _ = string.Equals(contractId, ContractId, StringComparison.Ordinal)
                ? contractId
                : throw new OptimizerException("Optimizer state contract_id is unsupported.");

            return new OptimizerStateArtifact(
                RequireSha256(RequireString(document, "configuration_sha256", "Configuration"), "Configuration"),
                OptimizerStateCompatibility.Parse(
                    document.GetProperty("optimizer_state_compatibility"),
                    RequireString(document, "optimizer_state_compatibility_sha256", "Compatibility SHA-256")
                ),
                ParseVariant(RequireString(document, "optimizer_variant", "Optimizer variant")),
                RequireSha256(
                    RequireString(document, "parameter_generation_id", "Parameter generation identity"),
                    "Parameter generation identity"
                ),
                ParsePayloadIdentity(document, "state_tensorpack", "State TensorPack"),
                ParsePayloadIdentity(document, "neuron_reset_generation_ledger", "Neuron reset generation ledger")
            );
        }
        catch (Exception error) when (error is JsonException or ArgumentException or OptimizerConfigurationException)
        {
            throw new OptimizerException("Optimizer state artifact must be strict UTF-8 JSON.", error);
        }
    }

    private static PayloadIdentity ParsePayloadIdentity(JsonElement owner, string propertyName, string role)
    {
        JsonElement document = owner.GetProperty(propertyName);
        RequireClosedObject(document, PayloadFieldCount, IsPayloadField, role);
        string byteCountText = RequireString(document, "byte_count", $"{role} byte count");
        ulong byteCount = 0;
        bool validByteCount =
            HasCanonicalPositiveDecimalGrammar(byteCountText)
            && ulong.TryParse(byteCountText, NumberStyles.None, CultureInfo.InvariantCulture, out byteCount);
        return validByteCount
            ? new PayloadIdentity(byteCount, RequireSha256(RequireString(document, "sha256", role), role))
            : throw new OptimizerException($"{role} byte count must be a positive canonical decimal string.");
    }
}
