using System;
using System.Collections.Generic;

namespace Kamerton.Contracts.V1.Capability;

/// <summary>Retained capability evidence artifact and producer metadata for composing evidence references.</summary>
internal sealed class CapabilityEvidenceArtifactBinding(
    ArtifactReference artifact,
    IReadOnlyList<string> producerArgv,
    string producerIdentitySha256
)
{
    private readonly ArtifactReference artifact = artifact ?? throw new ArgumentNullException(nameof(artifact));
    private readonly IReadOnlyList<string> producerArgv = producerArgv
        ?? throw new ArgumentNullException(nameof(producerArgv));

    internal CapabilityEvidenceReference RuntimeQuery(string pointer, string queryId, CapabilityDeviceKey deviceKey)
    {
        return CapabilityEvidenceReference.RuntimeQuery(
            artifact.Path,
            artifact.MediaType,
            artifact.ByteCount,
            artifact.Sha256,
            pointer,
            producerArgv,
            producerIdentitySha256,
            queryId,
            deviceKey
        );
    }

    internal CapabilityEvidenceReference CompileTarget(
        string pointer,
        TargetIdentity targetIdentity,
        CapabilityPredicateReference predicate
    )
    {
        return CapabilityEvidenceReference.CompileTarget(
            artifact.Path,
            artifact.MediaType,
            artifact.ByteCount,
            artifact.Sha256,
            pointer,
            producerArgv,
            producerIdentitySha256,
            targetIdentity,
            predicate
        );
    }
}
