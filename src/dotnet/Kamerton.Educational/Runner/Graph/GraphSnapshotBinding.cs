using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Snapshot;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.Educational.Runner.Graph;

/// <summary>
/// The current closed graph-snapshot projection, carried inline by the authenticated producer report.
/// </summary>
internal static class GraphSnapshotBinding
{
    internal static JsonElement Forward(
        AdmittedConfiguration configuration,
        EngineRequest request,
        ValidatedExecutionConfiguration execution,
        EducationalExecutionSnapshot parameters,
        ArtifactReference input,
        SnapshotPayload payload,
        JsonElement producer,
        SnapshotVersions versions
    )
    {
        return Create(
            configuration,
            request,
            execution,
            parameters,
            ContentIdentity(input),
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

    /// <summary>
    /// Binds the snapshot an output carries: gradients and diagnostic captures do; other outputs do not.
    /// </summary>
    internal static JsonElement? ForOutput(
        string outputName,
        AdmittedConfiguration configuration,
        EngineRequest request,
        ValidatedExecutionConfiguration execution,
        EducationalExecutionSnapshot parameters,
        ArtifactReference input,
        ArtifactReference target,
        SnapshotPayload payload,
        JsonElement producer,
        SnapshotVersions versions
    )
    {
        return outputName switch
        {
            "gradient_snapshot" => Backward(
                configuration,
                request,
                execution,
                parameters,
                input,
                target,
                payload,
                producer,
                versions
            ),
            "diagnostic_capture" => DiagnosticCapture(
                configuration,
                request,
                execution,
                parameters,
                input,
                target,
                payload,
                producer,
                versions
            ),
            _ => null,
        };
    }

    internal static JsonElement Backward(
        AdmittedConfiguration configuration,
        EngineRequest request,
        ValidatedExecutionConfiguration execution,
        EducationalExecutionSnapshot parameters,
        ArtifactReference input,
        ArtifactReference target,
        SnapshotPayload payload,
        JsonElement producer,
        SnapshotVersions versions
    )
    {
        return Gradient(
            configuration,
            request,
            execution,
            parameters,
            ContentIdentity(input),
            target,
            payload,
            producer,
            versions,
            request.Verb
        );
    }

    internal static JsonElement Gradient(
        AdmittedConfiguration configuration,
        EngineRequest request,
        ValidatedExecutionConfiguration execution,
        EducationalExecutionSnapshot parameters,
        JsonElement input,
        ArtifactReference target,
        SnapshotPayload payload,
        JsonElement producer,
        SnapshotVersions versions,
        string producerVerb
    )
    {
        return Create(
            configuration,
            request,
            execution,
            parameters,
            input,
            ContentIdentity(target),
            payload,
            producer,
            versions,
            new
            {
                producer_verb = producerVerb,
                phase = "backward",
                type = "gradient_snapshot_v1",
                payload_artifact_name = "gradient_snapshot",
            }
        );
    }

    internal static JsonElement DiagnosticCapture(
        AdmittedConfiguration configuration,
        EngineRequest request,
        ValidatedExecutionConfiguration execution,
        EducationalExecutionSnapshot parameters,
        ArtifactReference input,
        ArtifactReference target,
        SnapshotPayload payload,
        JsonElement producer,
        SnapshotVersions versions
    )
    {
        return Create(
            configuration,
            request,
            execution,
            parameters,
            ContentIdentity(input),
            ContentIdentity(target),
            payload,
            producer,
            versions,
            new
            {
                producer_verb = request.Verb,
                phase = "backward",
                type = "diagnostic_capture_v1",
                payload_artifact_name = "diagnostic_capture",
            }
        );
    }

    private static JsonElement Create(
        AdmittedConfiguration configuration,
        EngineRequest request,
        ValidatedExecutionConfiguration execution,
        EducationalExecutionSnapshot parameters,
        JsonElement input,
        JsonElement? target,
        SnapshotPayload payload,
        JsonElement producer,
        SnapshotVersions versions,
        object snapshot
    )
    {
        SnapshotParameterIdentity identity = SnapshotParameterIdentity.Create(
            configuration.ModelConfiguration,
            parameters.Parameters
        );
        return JsonSerializer.SerializeToElement(
            new
            {
                spec_versions = versions.SpecVersions,
                file_format_versions = versions.FileFormatVersions,
                protocol_versions = versions.ProtocolVersions,
                configuration_sha256 = configuration.ConfigurationSha256,
                parameter_inventory_sha256 = identity.InventorySha256,
                parameter_generation_id = parameters.ParameterGenerationId.Value,
                parameter_fingerprint_sha256 = identity.FingerprintSha256,
                optimizer_state_identity = (string?)null,
                prng_identity = (string?)null,
                input_artifact_identities = new[] { input },
                target_artifact_identity = target,
                execution_identities = new
                {
                    requested_execution = request.RequestedExecution,
                    resolved_execution = ExecutionConfigurationMapper.ToProtocol(execution),
                },
                producer_identity = producer,
                snapshot_identity = snapshot,
                payload_inventory_identity = new
                {
                    artifact = ContentIdentity(payload.Artifact),
                    records = payload.Inventory,
                    records_sha256 = ProtocolJson.CanonicalSha256(
                        JsonSerializer.SerializeToUtf8Bytes(payload.Inventory)
                    ),
                },
            }
        );
    }

    internal static JsonElement ContentIdentity(ArtifactReference artifact)
    {
        return SnapshotArtifactIdentity.Content(artifact);
    }
}
