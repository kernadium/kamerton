using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.SnapshotArtifacts;
using ParameterInventoryDigest = Kamerton.Contracts.Configuration.ParameterInventoryDigest;

namespace Kamerton.Optimized.Runner.Gradient;

/// <summary>
/// Existing gradient snapshot schema over the pre-update optimized registry and actual emitted record inventory.
/// </summary>
internal static class OptimizedGradientSnapshotBinding
{
    internal static JsonElement Create(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        OptimizedParameterRegistry parameters,
        ArtifactReference input,
        ArtifactReference target,
        SnapshotPayload payload,
        JsonElement producer,
        SnapshotVersions versions,
        string? producerVerb = null
    )
    {
        return CreateSnapshot(
            dispatch,
            configuration,
            parameters,
            input,
            target,
            payload,
            producer,
            versions,
            new
            {
                producer_verb = producerVerb ?? dispatch.Request.Verb,
                phase = "backward",
                type = "gradient_snapshot_v1",
                payload_artifact_name = "gradient_snapshot",
            }
        );
    }

    internal static JsonElement Forward(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        OptimizedParameterRegistry parameters,
        ArtifactReference input,
        SnapshotPayload payload,
        JsonElement producer,
        SnapshotVersions versions
    )
    {
        return CreateSnapshot(
            dispatch,
            configuration,
            parameters,
            input,
            null,
            payload,
            producer,
            versions,
            new
            {
                producer_verb = "forward",
                phase = "forward",
                type = "activation_cache_v1",
                payload_artifact_name = "activation_cache",
            }
        );
    }

    private static JsonElement CreateSnapshot(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        OptimizedParameterRegistry parameters,
        ArtifactReference input,
        ArtifactReference? target,
        SnapshotPayload payload,
        JsonElement producer,
        SnapshotVersions versions,
        object snapshotIdentity
    )
    {
        return JsonSerializer.SerializeToElement(
            new
            {
                spec_versions = versions.SpecVersions,
                file_format_versions = versions.FileFormatVersions,
                protocol_versions = versions.ProtocolVersions,
                configuration_sha256 = ConfigurationCodec.ComputeSha256(ConfigurationCodec.Serialize(configuration)),
                parameter_inventory_sha256 = ParameterInventoryDigest.ComputeSha256(configuration.ModelConfiguration),
                parameter_generation_id = parameters.ParameterGenerationId.Value,
                parameter_fingerprint_sha256 = parameters.Fingerprint.Value,
                optimizer_state_identity = (string?)null,
                prng_identity = (string?)null,
                input_artifact_identities = new[] { OptimizedPhaseIdentity.Content(input) },
                target_artifact_identity = target is null ? (JsonElement?)null : OptimizedPhaseIdentity.Content(target),
                execution_identities = new
                {
                    requested_execution = dispatch.Request.RequestedExecution,
                    resolved_execution = dispatch.Execution,
                },
                producer_identity = producer,
                snapshot_identity = snapshotIdentity,
                payload_inventory_identity = new
                {
                    artifact = OptimizedPhaseIdentity.Content(payload.Artifact),
                    records = payload.Inventory,
                    records_sha256 = ProtocolJson.CanonicalSha256(
                        JsonSerializer.SerializeToUtf8Bytes(payload.Inventory)
                    ),
                },
            }
        );
    }
}
