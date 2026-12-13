using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json;

namespace Kamerton.SnapshotArtifacts;

/// <content>
/// The producer identity inside a report or snapshot: implementation, source tree, toolchain, dependency locks
/// and build artifacts, each with its closed shape and sorted unique names.
/// </content>
internal static partial class SnapshotJson
{
    internal static void RequireProducerIdentity(JsonElement actual, JsonElement expected)
    {
        // A lawful different interpreted/unregistered producer may have different nullable members; it is
        // incompatible, not malformed.
        RequireProducerShape(actual);
        RequireCanonicalEquality(actual, expected, "producer_identity");
    }

    private static void RequireProducerShape(JsonElement producer)
    {
        RequireFields(producer, "implementation", "source", "toolchain", "dependency_locks", "build_artifacts");
        JsonElement implementation = producer.GetProperty("implementation");
        RequireFields(implementation, "projection_id", "family_id", "engine_id", "registered");
        RequireString(implementation.GetProperty("projection_id"));
        RequireString(implementation.GetProperty("family_id"));
        JsonElement registered = implementation.GetProperty("registered");
        if (registered.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
        {
            throw new JsonException("Producer registration must be a JSON boolean.");
        }

        if (registered.GetBoolean())
        {
            RequireString(implementation.GetProperty("engine_id"));
        }
        else
        {
            RequireNull(implementation.GetProperty("engine_id"));
        }

        RequireSourceIdentity(producer.GetProperty("source"));

        RequireArray(producer.GetProperty("toolchain"));
        foreach (JsonElement tool in producer.GetProperty("toolchain").EnumerateArray())
        {
            RequireFields(tool, "name", "version");
            RequireString(tool.GetProperty("name"));
            RequireString(tool.GetProperty("version"));
        }

        RequireOrderedNames(
            producer.GetProperty("toolchain").EnumerateArray().Select(tool => tool.GetProperty("name").GetString()!),
            requireNonempty: true
        );

        foreach (string name in new[] { "dependency_locks", "build_artifacts" })
        {
            RequireProducerFiles(producer.GetProperty(name));
        }
    }

    private static void RequireSourceIdentity(JsonElement source)
    {
        RequireFields(source, "commit", "tree", "roots");
        RequireArray(source.GetProperty("roots"));
        foreach (JsonElement root in source.GetProperty("roots").EnumerateArray())
        {
            RequireString(root);
        }

        RequireOrderedNames(
            source.GetProperty("roots").EnumerateArray().Select(root => root.GetString()!),
            requireNonempty: true
        );

        JsonElement commit = source.GetProperty("commit");
        if (
            commit.ValueKind != JsonValueKind.Null
                && (
                    commit.ValueKind != JsonValueKind.String || !SnapshotSourceContext.IsGitIdentity(commit.GetString())
                )
            || source.GetProperty("tree").ValueKind != JsonValueKind.String
            || !SnapshotSourceContext.IsGitIdentity(source.GetProperty("tree").GetString())
        )
        {
            throw new JsonException("Producer source Git identities are malformed.");
        }
    }

    private static void RequireProducerFiles(JsonElement files)
    {
        RequireFields(files, "files", "absence_reason");
        RequireArray(files.GetProperty("files"));
        foreach (JsonElement file in files.GetProperty("files").EnumerateArray())
        {
            RequireFields(file, "path", "sha256");
            RequireString(file.GetProperty("path"));
            RequireDigest(file.GetProperty("sha256"));
        }

        RequireOrderedNames(
            files.GetProperty("files").EnumerateArray().Select(file => file.GetProperty("path").GetString()!),
            requireNonempty: false
        );

        if (files.GetProperty("files").GetArrayLength() == 0)
        {
            RequireString(files.GetProperty("absence_reason"));
        }
        else
        {
            RequireNull(files.GetProperty("absence_reason"));
        }
    }

    private static void RequireOrderedNames(IEnumerable<string> names, bool requireNonempty)
    {
        string? previous = null;
        foreach (string name in names)
        {
            if (
                previous is not null
                && Encoding.UTF8.GetBytes(previous).AsSpan().SequenceCompareTo(Encoding.UTF8.GetBytes(name)) >= 0
            )
            {
                throw new JsonException("Producer identity names must be sorted and unique.");
            }

            previous = name;
        }

        if (requireNonempty && previous is null)
        {
            throw new JsonException("Producer identity requires a nonempty name inventory.");
        }
    }

    private static void RequireString(JsonElement value)
    {
        if (value.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(value.GetString()))
        {
            throw new JsonException("Producer identity requires a nonempty string.");
        }
    }

    private static void RequireNull(JsonElement value)
    {
        if (value.ValueKind != JsonValueKind.Null)
        {
            throw new JsonException("Producer identity requires an explicit null member.");
        }
    }
}
