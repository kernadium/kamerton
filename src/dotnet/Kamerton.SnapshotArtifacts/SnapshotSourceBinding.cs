using System;
using System.IO;
using System.Text;
using System.Text.Json;

namespace Kamerton.SnapshotArtifacts;

/// <summary>
/// Validates the existing seven-field verified source carrier; the harness, not an environment claim, proves it.
/// </summary>
internal static class SnapshotSourceBinding
{
    internal static JsonElement Validate(JsonElement value, SnapshotSourceContext? source)
    {
        if (source is null)
        {
            throw new InvalidDataException("Session source facts must match the independently verified carrier.");
        }
        SnapshotJson.RequireFields(
            value,
            "source_commit",
            "source_tree",
            "source_object_format",
            "source_input_paths",
            "spec_versions",
            "file_format_versions",
            "protocol_versions"
        );
        JsonElement commit = value.GetProperty("source_commit");
        string? publicCommit =
            commit.ValueKind == JsonValueKind.Null ? null
            : commit.ValueKind == JsonValueKind.String ? commit.GetString()
            : throw new JsonException("Public source commit must be null or a Git identity.");
        if (
            publicCommit != source.Commit
            || value.GetProperty("source_tree").ValueKind != JsonValueKind.String
            || value.GetProperty("source_tree").GetString() != source.Tree
            || value.GetProperty("source_object_format").ValueKind != JsonValueKind.String
            || value.GetProperty("source_object_format").GetString() != "sha1"
        )
        {
            throw new JsonException(
                "Session carrier differs from captured source facts or their supported Git object format."
            );
        }
        RequirePaths(value.GetProperty("source_input_paths"));
        try
        {
            SnapshotVersions.ReadEmbedded().RequireCompatible(value);
        }
        catch (ArgumentException error)
        {
            throw new JsonException("Session source carrier meanings differ from the compiled consumer.", error);
        }
        return value.Clone();
    }

    private static void RequirePaths(JsonElement paths)
    {
        SnapshotJson.RequireArray(paths);
        if (paths.GetArrayLength() == 0)
        {
            throw new JsonException("Session source input paths must be nonempty.");
        }
        byte[]? previous = null;
        foreach (JsonElement item in paths.EnumerateArray())
        {
            string path =
                item.ValueKind == JsonValueKind.String
                    ? item.GetString()!
                    : throw new JsonException("Session source input paths must be strings.");
            if (
                string.IsNullOrEmpty(path)
                || path.Contains('\0', StringComparison.Ordinal)
                || path.Contains('\\', StringComparison.Ordinal)
                || path.StartsWith('/', StringComparison.Ordinal)
                || Array.Exists(path.Split('/'), part => part is "" or "." or "..")
            )
            {
                throw new JsonException("Session source input path must be canonical and repository-relative.");
            }
            byte[] current = Encoding.UTF8.GetBytes(path);
            if (previous is not null && previous.AsSpan().SequenceCompareTo(current) >= 0)
            {
                throw new JsonException("Session source input paths must retain exact unique UTF-8 order.");
            }
            previous = current;
        }
    }
}
