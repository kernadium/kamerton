using System;
using System.IO;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.InMemory;

namespace Kamerton.Educational.Tests.Optimizer.Artifact;

/// <summary>Test store that names one exact optimizer stage for manual recovery.</summary>
internal sealed class OptimizerManualRecoveryStore(string failureDestination) : IStagedArtifactStore
{
    private readonly InMemoryStagedArtifactStore inner = new(4 * 1024 * 1024);

    public StagedArtifact Stage(string destination, Stream source, ulong byteCount, string artifactName)
    {
        return inner.Stage(destination, source, byteCount, artifactName);
    }

    public void Preflight(StagedArtifact artifact)
    {
        inner.Preflight(artifact);
    }

    public void Publish(StagedArtifact artifact)
    {
        inner.Publish(artifact);
    }

    public StagedArtifactDeleteResult Delete(StagedArtifact artifact)
    {
        return string.Equals(artifact.Destination, failureDestination, StringComparison.Ordinal)
            ? throw new ArtifactWriteException(
                ArtifactWriteException.OutputCleanupFailed,
                "Injected staged-output cleanup failure.",
                manualRecoveryPaths: [failureDestination]
            )
            : inner.Delete(artifact);
    }
}
