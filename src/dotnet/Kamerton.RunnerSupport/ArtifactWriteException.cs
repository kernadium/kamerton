using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;

namespace Kamerton.RunnerSupport;

internal sealed class ArtifactWriteException : IOException
{
    internal const string OutputAlreadyExists = "output_already_exists";
    internal const string OutputCleanupFailed = "output_cleanup_failed";
    internal const string OutputCommitFailed = "output_commit_failed";
    internal const string OutputResourceLimitExceeded = "output_resource_limit_exceeded";
    internal const string OutputSetMismatch = "output_set_mismatch";
    internal const string PathEscape = "path_escape";

    internal ArtifactWriteException(
        string code,
        string message,
        Exception? innerException = null,
        IReadOnlyList<string>? recoveredPublishedPaths = null,
        IReadOnlyList<string>? manualRecoveryPaths = null
    )
        : base(message, innerException)
    {
        Code = code;
        RecoveredPublishedPaths = CopyPaths(recoveredPublishedPaths);
        ManualRecoveryPaths = CopyPaths(manualRecoveryPaths);
    }

    internal string Code { get; }

    internal IReadOnlyList<string> RecoveredPublishedPaths { get; }

    internal IReadOnlyList<string> ManualRecoveryPaths { get; }

    private static ReadOnlyCollection<string> CopyPaths(IReadOnlyList<string>? paths)
    {
        if (paths is null || paths.Count == 0)
        {
            return Array.AsReadOnly<string>([]);
        }

        string[] copy = new string[paths.Count];
        for (int pathIndex = 0; pathIndex < paths.Count; pathIndex++)
        {
            copy[pathIndex] = paths[pathIndex]
                ?? throw new ArgumentException("Recovery paths cannot contain null.", nameof(paths));
        }

        return new ReadOnlyCollection<string>(copy);
    }
}
