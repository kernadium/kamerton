using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <content>
/// Retained objects: an artifact's identity and generator provenance, and its payload, read once and authenticated
/// by SHA-256.
/// </content>
internal static partial class SelftestComparisonRecords
{
    internal static void Artifact(
        JsonElement artifact,
        Func<string, byte[]> read,
        Dictionary<string, byte[]>? authenticated = null
    )
    {
        SnapshotJson.RequireFields(
            artifact,
            "role",
            "path",
            "contract_id",
            "media_type",
            "byte_count",
            "sha256",
            "provenance"
        );
        _ = Identifier(artifact.GetProperty("role"));
        if (
            !ArtifactIdentitySyntax.IsContractId(Text(artifact.GetProperty("contract_id")))
            || !ArtifactIdentitySyntax.IsMediaType(Text(artifact.GetProperty("media_type")))
        )
        {
            throw new JsonException("Selftest artifact contract or media type is malformed.");
        }
        string digest = Text(artifact.GetProperty("sha256"));
        SnapshotJson.RequireDigest(artifact.GetProperty("sha256"));
        RequireText(artifact.GetProperty("path"), "objects/sha256/" + digest[..2] + "/" + digest);
        JsonElement provenance = artifact.GetProperty("provenance");
        SnapshotJson.RequireFields(provenance, "input_sha256", "producer_id", "input_files");
        _ = Identifier(provenance.GetProperty("producer_id"));
        InputFiles(provenance.GetProperty("input_files"));
        DigestArray(provenance.GetProperty("input_sha256"));
        Payload(artifact, read, authenticated);
    }

    internal static void Payload(
        JsonElement identity,
        Func<string, byte[]> read,
        Dictionary<string, byte[]>? authenticated = null
    )
    {
        SnapshotJson.RequireDigest(identity.GetProperty("sha256"));
        SnapshotJson.RequireCount(identity.GetProperty("byte_count"));
        string digest = identity.GetProperty("sha256").GetString()!;
        byte[] bytes = ReadAuthenticated(digest, read, authenticated ?? [with(StringComparer.Ordinal)]);
        if (identity.GetProperty("byte_count").GetString() != bytes.LongLength.ToString(CultureInfo.InvariantCulture))
        {
            throw new JsonException("Selftest retained object identity mismatch.");
        }
    }

    internal static byte[] ReadAuthenticated(
        string digest,
        Func<string, byte[]> read,
        Dictionary<string, byte[]> authenticated
    )
    {
        if (!authenticated.TryGetValue(digest, out byte[]? bytes))
        {
            bytes = (byte[])read(digest).Clone();
            if (bytes.Length == 0 || Convert.ToHexStringLower(SHA256.HashData(bytes)) != digest)
            {
                throw new JsonException("Selftest retained object identity mismatch.");
            }
            authenticated.Add(digest, bytes);
        }
        return (byte[])bytes.Clone();
    }

    internal static void InputFiles(JsonElement array)
    {
        SnapshotJson.RequireArray(array);
        string[] paths = [.. array.EnumerateArray().Select(Text)];
        if (
            paths.Length == 0
            || !paths.SequenceEqual(paths.Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal))
            || paths.Any(path =>
                path.Contains('\\', StringComparison.Ordinal)
                || path.Contains('\0', StringComparison.Ordinal)
                || path.Split('/').Any(part => part is "" or "." or "..")
            )
        )
        {
            throw new JsonException(
                "Generator inputs must be sorted unique canonical relative filenames. One portable input "
                    + "list makes regeneration reproducible. Use repository-relative paths and sort/deduplicate them; do not add "
                    + "absolute paths, traversal, backslashes or fingerprint substitutes. This input-format invariant is non-waivable."
            );
        }
    }

    internal static void DigestArray(JsonElement array)
    {
        SnapshotJson.RequireArray(array);
        foreach (JsonElement value in array.EnumerateArray())
        {
            SnapshotJson.RequireDigest(value);
        }
        string[] digests = [.. array.EnumerateArray().Select(value => value.GetString()!)];
        if (!digests.SequenceEqual(digests.Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal)))
        {
            throw new JsonException("Selftest provenance inputs must be unique and ordered.");
        }
    }
}
