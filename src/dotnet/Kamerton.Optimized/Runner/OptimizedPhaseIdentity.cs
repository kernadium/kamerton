using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.Optimized.Runner;

/// <summary>
/// Original authenticated source identities, independent of relocation, batch role spelling, and compute rounding.
/// </summary>
internal sealed record OptimizedPhaseIdentity(
    string ConfigurationSha256,
    ArtifactReference Input,
    ArtifactReference Target,
    ArtifactReference Freeze
)
{
    internal string Bind(string nativeIdentity)
    {
        return ProtocolJson.CanonicalSha256(
            JsonSerializer.SerializeToUtf8Bytes(
                new
                {
                    native_identity_sha256 = nativeIdentity,
                    configuration_sha256 = ConfigurationSha256,
                    input_artifact_identity = Content(Input, "input"),
                    target_artifact_identity = Content(Target, "target"),
                    freeze_selection_artifact_identity = Content(Freeze, "freeze_selection"),
                }
            )
        );
    }

    internal static JsonElement Content(ArtifactReference artifact, string? logicalRole = null)
    {
        return SnapshotArtifactIdentity.Content(artifact, logicalRole);
    }
}
