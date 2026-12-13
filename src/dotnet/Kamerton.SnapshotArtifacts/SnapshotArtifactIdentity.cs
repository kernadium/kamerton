using System.Text.Json;
using Kamerton.Contracts.V1;

namespace Kamerton.SnapshotArtifacts;

/// <summary>The single closed location-independent content projection; paths never become content identity.</summary>
internal static class SnapshotArtifactIdentity
{
    internal static JsonElement Content(ArtifactReference artifact, string? logicalRole = null)
    {
        return JsonSerializer.SerializeToElement(
            new
            {
                name = logicalRole ?? artifact.Name,
                contract_id = artifact.ContractId,
                media_type = artifact.MediaType,
                byte_count = artifact.ByteCount,
                sha256 = artifact.Sha256,
            }
        );
    }
}
