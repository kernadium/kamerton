using System;
using System.Linq;

namespace Kamerton.SnapshotArtifacts;

/// <summary>
/// Immutable orchestration-supplied source facts; external source/build evidence, not these claims, proves linkage.
/// </summary>
internal sealed class SnapshotSourceContext
{
    internal const string CommitEnvironmentVariable = "KAMERTON_SOURCE_COMMIT";
    internal const string TreeEnvironmentVariable = "KAMERTON_SOURCE_TREE";

    private SnapshotSourceContext(string? commit, string tree)
    {
        Commit = commit;
        Tree = tree;
    }

    internal string? Commit { get; }
    internal string Tree { get; }

    internal static SnapshotSourceContext? Capture()
    {
        // Read each fact once per invocation; unrelated operations do not require snapshot authority.
        string? commit = Environment.GetEnvironmentVariable(CommitEnvironmentVariable);
        string? tree = Environment.GetEnvironmentVariable(TreeEnvironmentVariable);
        return FromValues(commit, tree);
    }

    internal static SnapshotSourceContext? FromValues(string? commit, string? tree)
    {
        return (commit is null || IsGitIdentity(commit)) && IsGitIdentity(tree)
            ? new SnapshotSourceContext(commit, tree!)
            : null;
    }

    internal static bool IsGitIdentity(string? value)
    {
        return value is { Length: 40 }
            && value.All(character => character is >= '0' and <= '9' or >= 'a' and <= 'f')
            && value.Any(character => character != '0');
    }
}
