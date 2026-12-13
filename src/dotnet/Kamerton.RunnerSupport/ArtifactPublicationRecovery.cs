using System;
using System.Collections.Generic;
using System.Linq;

namespace Kamerton.RunnerSupport;

/// <summary>Tracks transaction-owned artifact identities and assembles exact recovery evidence.</summary>
internal sealed class ArtifactPublicationRecovery
{
    private readonly List<StagedArtifact> outputArtifacts = [];
    private readonly HashSet<StagedArtifact> publishAttempted = [];
    private readonly IStagedArtifactStore store;
    private StagedArtifact? reportArtifact;

    internal ArtifactPublicationRecovery(IStagedArtifactStore store)
    {
        this.store = store ?? throw new ArgumentNullException(nameof(store));
    }

    internal void RegisterOutput(StagedArtifact artifact)
    {
        ArgumentNullException.ThrowIfNull(artifact);
        outputArtifacts.Add(artifact);
    }

    internal void RegisterReport(StagedArtifact artifact)
    {
        ArgumentNullException.ThrowIfNull(artifact);
        if (reportArtifact is not null)
        {
            throw new InvalidOperationException("The commit-marker report is already registered.");
        }

        reportArtifact = artifact;
    }

    internal void MarkPublishAttempt(StagedArtifact artifact)
    {
        ArgumentNullException.ThrowIfNull(artifact);
        publishAttempted.Add(artifact);
    }

    internal ArtifactCleanupResult Cleanup()
    {
        List<string> recoveredPublishedPaths = [];
        List<string> manualRecoveryPaths = [];
        List<Exception> errors = [];
        bool preserveOutputs = false;
        if (reportArtifact is not null)
        {
            bool reportRemoved = TryDelete(reportArtifact, recoveredPublishedPaths, manualRecoveryPaths, errors);
            preserveOutputs = !reportRemoved && publishAttempted.Contains(reportArtifact);
        }

        if (preserveOutputs)
        {
            foreach (StagedArtifact artifact in outputArtifacts)
            {
                AddDistinct(manualRecoveryPaths, [artifact.Destination]);
            }
        }
        else
        {
            foreach (StagedArtifact artifact in outputArtifacts)
            {
                TryDelete(artifact, recoveredPublishedPaths, manualRecoveryPaths, errors);
            }
        }

        return new ArtifactCleanupResult(recoveredPublishedPaths, manualRecoveryPaths, errors);
    }

    internal static ArtifactWriteException CreateCleanupException(
        string message,
        ArtifactCleanupResult cleanup,
        Exception? originalError
    )
    {
        string evidence = message;
        if (cleanup.RecoveredPublishedPaths.Count != 0)
        {
            evidence += " Recovered published paths: " + JoinPaths(cleanup.RecoveredPublishedPaths) + ".";
        }

        if (cleanup.ManualRecoveryPaths.Count != 0)
        {
            evidence += " Manual recovery required for paths: " + JoinPaths(cleanup.ManualRecoveryPaths) + ".";
        }

        List<Exception> causes = [];
        if (originalError is not null)
        {
            causes.Add(originalError);
        }

        causes.AddRange(cleanup.Errors);
        Exception inner = causes.Count == 1 ? causes[0] : new AggregateException(causes);
        return new ArtifactWriteException(
            ArtifactWriteException.OutputCleanupFailed,
            evidence,
            inner,
            cleanup.RecoveredPublishedPaths,
            cleanup.ManualRecoveryPaths
        );
    }

    internal static ArtifactWriteException CreateRecoveredException(Exception error, ArtifactCleanupResult cleanup)
    {
        string message =
            $"{error.Message} Recovered published paths: " + JoinPaths(cleanup.RecoveredPublishedPaths) + ".";
        string code = error is ArtifactWriteException artifactError
            ? artifactError.Code
            : ArtifactWriteException.OutputCommitFailed;
        return new ArtifactWriteException(code, message, error, cleanup.RecoveredPublishedPaths, []);
    }

    private bool TryDelete(
        StagedArtifact artifact,
        List<string> recoveredPublishedPaths,
        List<string> manualRecoveryPaths,
        List<Exception> errors
    )
    {
        try
        {
            StagedArtifactDeleteResult result = store.Delete(artifact);
            if (result == StagedArtifactDeleteResult.PublishedRemoved)
            {
                recoveredPublishedPaths.Add(artifact.Destination);
            }

            return true;
        }
        catch (Exception error)
        {
            errors.Add(error);
            if (error is ArtifactWriteException artifactError && artifactError.ManualRecoveryPaths.Count != 0)
            {
                AddDistinct(manualRecoveryPaths, artifactError.ManualRecoveryPaths);
            }
            else if (publishAttempted.Contains(artifact))
            {
                AddDistinct(manualRecoveryPaths, [artifact.Destination]);
            }

            return false;
        }
    }

    private static void AddDistinct(List<string> destination, IReadOnlyList<string> candidates)
    {
        foreach (string candidate in candidates)
        {
            if (!destination.Contains(candidate, StringComparer.Ordinal))
            {
                destination.Add(candidate);
            }
        }
    }

    private static string JoinPaths(IReadOnlyList<string> paths)
    {
        return string.Join(", ", paths);
    }
}

/// <summary>Complete evidence from one best-effort artifact cleanup pass.</summary>
internal sealed record ArtifactCleanupResult(
    IReadOnlyList<string> RecoveredPublishedPaths,
    IReadOnlyList<string> ManualRecoveryPaths,
    IReadOnlyList<Exception> Errors
);
