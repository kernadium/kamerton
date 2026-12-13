using System.Globalization;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Training;

namespace Kamerton.Educational.Runner.Optimizer;

/// <summary>
/// Existing authenticated transaction inputs projected for native freshness, not an optimizer age or wire artifact.
/// </summary>
internal static class OptimizerTransactionIdentity
{
    internal static string Apply(
        string configurationSha256,
        EducationalTrainingSnapshot source,
        GradientRegistry gradients,
        FreezeSelection freeze,
        OptimizerPhaseIdentity? phase
    )
    {
        using ParameterGenerationFingerprint fingerprint = new();
        foreach (GradientRegistryEntry gradient in gradients)
        {
            fingerprint.Append(
                gradient.Name.CanonicalName,
                gradient.Tensor.Shape,
                gradient.Tensor.GetReadOnlyStorage<float>()
            );
        }

        return Digest(
            new
            {
                kind = "optimizer-update",
                configuration_sha256 = configurationSha256,
                source_configuration_sha256 = source.SourceConfigurationSha256,
                initialization_identity_sha256 = source.GenerationLedger.InitializationEventIdentitySha256,
                ledger_sha256 = source.GenerationLedgerSha256,
                gradient_fingerprint_sha256 = fingerprint.Complete(gradients.Count).Value,
                input_artifact_identity = phase is null ? (JsonElement?)null : LogicalRole(phase.Input, "input"),
                target_artifact_identity = phase is null ? (JsonElement?)null : LogicalRole(phase.Target, "target"),
                freeze_selection_artifact_identity = phase?.FreezeSelection ?? FreezeIdentity(freeze),
            }
        );
    }

    private static JsonElement LogicalRole(JsonElement identity, string role)
    {
        // Train's step-prefixed transport roles denote the same logical phase sources as standalone input/target.
        return JsonSerializer.SerializeToElement(
            new
            {
                name = role,
                contract_id = identity.GetProperty("contract_id"),
                media_type = identity.GetProperty("media_type"),
                byte_count = identity.GetProperty("byte_count"),
                sha256 = identity.GetProperty("sha256"),
            }
        );
    }

    private static JsonElement FreezeIdentity(FreezeSelection selection)
    {
        string[] values =
        [
            .. selection.FrozenCohortOrdinals.ToArray().Select(value => value.ToString(CultureInfo.InvariantCulture)),
        ];
        byte[] bytes = ProtocolJson.Canonicalize(
            JsonSerializer.SerializeToUtf8Bytes(new { frozen_cohort_ordinals = values })
        );
        return GraphSnapshotBinding.ContentIdentity(
            new ArtifactReference(
                "freeze_selection",
                ProtocolConstants.ContractId,
                "application/json",
                "freeze_selection",
                bytes.Length.ToString(CultureInfo.InvariantCulture),
                System.Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(bytes))
            )
        );
    }

    private static string Digest(object value)
    {
        return ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(value));
    }
}
