using System;
using System.IO;

namespace Kamerton.RunnerSupport;

/// <summary>
/// Stages verified temporary siblings and publishes them with create-once filesystem moves.
/// File bytes are flushed to stable storage before publication. The BCL has no portable directory
/// fsync, so the containing directory entry is not promised durable across a power-loss crash.
/// Staged and final paths are authenticated immediately around the move under the cooperative-
/// workspace threat model. These point-in-time checks are not atomic identity protection: an active
/// same-principal process can swap a path in a hash-to-move/delete gap or after publication. Readers
/// therefore authenticate report and output byte identities before consuming them.
/// </summary>
internal sealed class FileSystemStagedArtifactStore : IStagedArtifactStore
{
    private readonly object storeIdentity = new();
    private readonly Action<string> removeFailedStage;

    internal FileSystemStagedArtifactStore(Action<string>? removeFailedStage = null)
    {
        this.removeFailedStage = removeFailedStage ?? FileSystemArtifactBytes.RemoveFailedStage;
    }

    public StagedArtifact Stage(string destination, Stream source, ulong byteCount, string artifactName)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (!source.CanRead)
        {
            throw new ArgumentException("Artifact source must be readable.", nameof(source));
        }

        string canonicalDestination = Path.GetFullPath(destination);
        string parent = Path.GetDirectoryName(canonicalDestination)
            ?? throw new ArtifactWriteException(
                ArtifactWriteException.PathEscape,
                "Artifact destination has no parent directory."
            );
        Directory.CreateDirectory(parent);
        ArtifactPath.ValidatePublicationDestination(canonicalDestination, parent);
        (string stagedPath, string sha256) = FileSystemArtifactBytes.StageVerifiedSibling(
            canonicalDestination,
            source,
            byteCount,
            artifactName,
            removeFailedStage
        );
        FileSystemArtifactState state = new(stagedPath);
        return new StagedArtifact(storeIdentity, state, canonicalDestination, byteCount, sha256);
    }

    public void Preflight(StagedArtifact artifact)
    {
        FileSystemArtifactState state = RequireState(artifact);
        RequireStaged(state);
        if (File.Exists(artifact.Destination) || Directory.Exists(artifact.Destination))
        {
            throw new ArtifactWriteException(
                ArtifactWriteException.OutputAlreadyExists,
                "Artifact destination must be fresh."
            );
        }
    }

    public void Publish(StagedArtifact artifact)
    {
        FileSystemArtifactState state = RequireState(artifact);
        RequireStaged(state);
        AuthenticateForPublication(
            state.StagedPath,
            artifact,
            "Staged artifact identity changed before create-once publication."
        );
        try
        {
            File.Move(state.StagedPath, artifact.Destination, overwrite: false);
            state.Location = ArtifactLocation.Published;
        }
        catch (IOException error) when (File.Exists(artifact.Destination) || Directory.Exists(artifact.Destination))
        {
            throw new ArtifactWriteException(
                ArtifactWriteException.OutputAlreadyExists,
                "Artifact destination must be fresh.",
                error
            );
        }

        AuthenticateForPublication(
            artifact.Destination,
            artifact,
            "Published artifact identity changed during create-once publication."
        );
    }

    public StagedArtifactDeleteResult Delete(StagedArtifact artifact)
    {
        FileSystemArtifactState state = RequireState(artifact);
        return state.Location switch
        {
            ArtifactLocation.Staged => DeleteStaged(artifact, state),
            ArtifactLocation.Published => DeletePublished(artifact, state),
            ArtifactLocation.Deleted => StagedArtifactDeleteResult.AlreadyAbsent,
            _ => throw new InvalidOperationException("Unknown staged-artifact location."),
        };
    }

    private FileSystemArtifactState RequireState(StagedArtifact artifact)
    {
        ArgumentNullException.ThrowIfNull(artifact);
        return
            ReferenceEquals(artifact.StoreIdentity, storeIdentity)
            && artifact.StoreState is FileSystemArtifactState state
            ? state
            : throw new ArgumentException("The staged artifact belongs to a different store.", nameof(artifact));
    }

    private static void RequireStaged(FileSystemArtifactState state)
    {
        if (state.Location != ArtifactLocation.Staged)
        {
            throw new InvalidOperationException("The artifact is no longer staged.");
        }
    }

    private static StagedArtifactDeleteResult DeleteStaged(StagedArtifact artifact, FileSystemArtifactState state)
    {
        if (!File.Exists(state.StagedPath))
        {
            if (Directory.Exists(state.StagedPath))
            {
                throw ManualRecoveryRequired(state.StagedPath, "Staged artifact was replaced by a directory.");
            }

            state.Location = ArtifactLocation.Deleted;
            return StagedArtifactDeleteResult.AlreadyAbsent;
        }

        AuthenticateForRemoval(state.StagedPath, artifact, "staged");
        RemoveAuthenticatedPath(state.StagedPath, "staged");
        state.Location = ArtifactLocation.Deleted;
        return StagedArtifactDeleteResult.StagedRemoved;
    }

    private static StagedArtifactDeleteResult DeletePublished(StagedArtifact artifact, FileSystemArtifactState state)
    {
        if (!File.Exists(artifact.Destination))
        {
            if (Directory.Exists(artifact.Destination))
            {
                throw ManualRecoveryRequired(
                    artifact.Destination,
                    "Published artifact destination was replaced by a directory."
                );
            }

            state.Location = ArtifactLocation.Deleted;
            return StagedArtifactDeleteResult.AlreadyAbsent;
        }

        AuthenticateForRemoval(artifact.Destination, artifact, "published");
        RemoveAuthenticatedPath(artifact.Destination, "published");
        state.Location = ArtifactLocation.Deleted;
        return StagedArtifactDeleteResult.PublishedRemoved;
    }

    private static void RemoveAuthenticatedPath(string path, string location)
    {
        try
        {
            File.Delete(path);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            throw ManualRecoveryRequired(path, $"The authenticated {location} path could not be removed.", error);
        }
    }

    private static void AuthenticateForPublication(string path, StagedArtifact artifact, string message)
    {
        try
        {
            FileSystemArtifactBytes.AuthenticateExactPath(path, artifact);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            throw new ArtifactWriteException(
                ArtifactWriteException.OutputCommitFailed,
                $"{message} The report must remain absent; inspect this path manually: {path}.",
                error,
                manualRecoveryPaths: [path]
            );
        }
    }

    private static void AuthenticateForRemoval(string path, StagedArtifact artifact, string location)
    {
        try
        {
            FileSystemArtifactBytes.AuthenticateExactPath(path, artifact);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            throw ManualRecoveryRequired(
                path,
                $"The {location} path no longer matches the transaction-owned byte identity.",
                error
            );
        }
    }

    private static ArtifactWriteException ManualRecoveryRequired(
        string path,
        string message,
        Exception? innerException = null
    )
    {
        return new ArtifactWriteException(
            ArtifactWriteException.OutputCleanupFailed,
            $"{message} Manual recovery required for path: {path}.",
            innerException,
            manualRecoveryPaths: [path]
        );
    }

    private sealed class FileSystemArtifactState(string stagedPath)
    {
        internal string StagedPath { get; } = stagedPath;

        internal ArtifactLocation Location { get; set; } = ArtifactLocation.Staged;
    }

    private enum ArtifactLocation
    {
        Staged,
        Published,
        Deleted,
    }
}
