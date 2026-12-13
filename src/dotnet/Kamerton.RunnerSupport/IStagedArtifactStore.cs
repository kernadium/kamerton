using System.IO;

namespace Kamerton.RunnerSupport;

/// <summary>
/// Runner-owned port for staging, preflighting, publishing, and removing one artifact.
/// </summary>
internal interface IStagedArtifactStore
{
    /// <summary>Stages and independently verifies exactly one declared byte extent.</summary>
    StagedArtifact Stage(string destination, Stream source, ulong byteCount, string artifactName);

    /// <summary>Refuses unless the staged artifact can still publish create-once.</summary>
    void Preflight(StagedArtifact artifact);

    /// <summary>
    /// Publishes create-once and performs a point-in-time final-byte authentication before return.
    /// This is not an atomic defense against an active same-principal path swap.
    /// </summary>
    void Publish(StagedArtifact artifact);

    /// <summary>
    /// Best-effort removes an artifact whose current path authenticates in a cooperative workspace;
    /// otherwise it refuses with manual-recovery evidence.
    /// </summary>
    StagedArtifactDeleteResult Delete(StagedArtifact artifact);
}
