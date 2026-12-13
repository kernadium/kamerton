using System;
using System.IO;
using Kamerton.RunnerSupport;

namespace Kamerton.Educational.Tests;

/// <summary>Injects one bounded publication failure and an optional recovery failure.</summary>
internal sealed class FaultInjectingStagedArtifactStore(
    IStagedArtifactStore inner,
    int failingPublishCall,
    bool failAfterPublish,
    string? deleteFailureDestination
) : IStagedArtifactStore
{
    private int publishCallCount;
    private bool publishFailurePending = true;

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
        publishCallCount++;
        bool fail = publishFailurePending && publishCallCount == failingPublishCall;
        if (fail && !failAfterPublish)
        {
            publishFailurePending = false;
            throw new IOException("Injected publication failure.");
        }

        inner.Publish(artifact);
        if (fail)
        {
            publishFailurePending = false;
            throw new IOException("Injected late publication failure.");
        }
    }

    public StagedArtifactDeleteResult Delete(StagedArtifact artifact)
    {
        return
            deleteFailureDestination is not null
            && string.Equals(artifact.Destination, deleteFailureDestination, NativePathComparison())
            ? throw new IOException("Injected recovery failure.")
            : inner.Delete(artifact);
    }

    private static StringComparison NativePathComparison()
    {
        return OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
    }
}
