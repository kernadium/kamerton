using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>Authenticated retained case metadata; does not select a backend or execute a comparison.</summary>
internal sealed class RetainedSelftestCase
{
    private readonly Dictionary<string, ArtifactReference> artifacts;
    private readonly Func<string, byte[]> read;

    private RetainedSelftestCase(
        JsonElement source,
        Dictionary<string, ArtifactReference> artifacts,
        Func<string, byte[]> read
    )
    {
        CaseId = SelftestComparisonRecords.Identifier(source.GetProperty("case_id"));
        NumericMode = SelftestComparisonRecords.Text(source.GetProperty("numeric_mode"));
        VariantId = SelftestComparisonRecords.Identifier(source.GetProperty("variant_id"));
        string[] sites =
        [
            .. source.GetProperty("comparison_sites").EnumerateArray().Select(SelftestComparisonRecords.Identifier),
        ];
        if (
            sites.Length == 0
            || !sites.SequenceEqual(sites.Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal))
        )
        {
            throw new JsonException("Retained selftest comparison sites must be nonempty, sorted and unique.");
        }
        ComparisonSites = Array.AsReadOnly(sites);
        this.artifacts = artifacts;
        this.read = read;
    }

    internal string CaseId { get; }
    internal string NumericMode { get; }
    internal string VariantId { get; }
    internal IReadOnlyList<string> ComparisonSites { get; }

    internal static RetainedSelftestCase Authenticate(
        byte[] bytes,
        ulong byteCount,
        string sha256,
        Func<string, byte[]> read
    )
    {
        SnapshotJson.RequireDigest(sha256);
        if (
            (ulong)bytes.LongLength != byteCount
            || Convert.ToHexStringLower(SHA256.HashData(bytes)) != sha256
            || !bytes.AsSpan().SequenceEqual(ProtocolJson.Canonicalize(bytes))
        )
        {
            throw new JsonException("Retained selftest case is not its authenticated canonical bytes.");
        }
        using JsonDocument document = JsonDocument.Parse(bytes);
        JsonElement source = document.RootElement;
        SnapshotJson.RequireFields(
            source,
            "artifact_set_kind",
            "artifacts",
            "case_id",
            "comparison_sites",
            "contract_id",
            "generation_identity",
            "golden_status",
            "numeric_mode",
            "roster_id",
            "variant_id"
        );
        SelftestComparisonRecords.RequireText(source.GetProperty("contract_id"), "kamerton:case_manifest:1.0");
        string mode = SelftestComparisonRecords.Text(source.GetProperty("numeric_mode"));
        if (mode is not ("fp32" or "bf16"))
        {
            throw new JsonException("Retained selftest case requires its explicit fp32 or bf16 numeric mode.");
        }
        SnapshotJson.RequireArray(source.GetProperty("artifacts"));
        Dictionary<string, ArtifactReference> artifacts = [with(StringComparer.Ordinal)];
        foreach (JsonElement artifact in source.GetProperty("artifacts").EnumerateArray())
        {
            SnapshotJson.RequireFields(
                artifact,
                "role",
                "contract_id",
                "media_type",
                "path",
                "byte_count",
                "sha256",
                "provenance"
            );
            string role = SelftestComparisonRecords.Identifier(artifact.GetProperty("role"));
            SnapshotJson.RequireCount(artifact.GetProperty("byte_count"));
            SnapshotJson.RequireDigest(artifact.GetProperty("sha256"));
            string digest = SelftestComparisonRecords.Text(artifact.GetProperty("sha256"));
            string path = SelftestComparisonRecords.Text(artifact.GetProperty("path"));
            if (
                path != "objects/sha256/" + digest[..2] + "/" + digest
                || !artifacts.TryAdd(
                    role,
                    new ArtifactReference(
                        role,
                        SelftestComparisonRecords.Text(artifact.GetProperty("contract_id")),
                        SelftestComparisonRecords.Text(artifact.GetProperty("media_type")),
                        path,
                        SelftestComparisonRecords.Text(artifact.GetProperty("byte_count")),
                        digest
                    )
                )
            )
            {
                throw new JsonException("Retained selftest case has an invalid CAS path or duplicate artifact role.");
            }
        }
        return artifacts.Count != 0
            ? new RetainedSelftestCase(source, artifacts, read)
            : throw new JsonException("Retained selftest case must have a nonempty artifact inventory.");
    }

    internal RetainedSelftestArtifact ReadArtifact(string role, string contractId, string mediaType)
    {
        if (
            !artifacts.TryGetValue(role, out ArtifactReference? identity)
            || identity.ContractId != contractId
            || identity.MediaType != mediaType
        )
        {
            throw new JsonException("Retained selftest case lacks the required typed artifact: " + role);
        }
        byte[] bytes = (byte[])read(identity.Sha256).Clone();
        ulong count = ulong.Parse(identity.ByteCount, CultureInfo.InvariantCulture);
        return (ulong)bytes.LongLength == count && Convert.ToHexStringLower(SHA256.HashData(bytes)) == identity.Sha256
            ? new RetainedSelftestArtifact(identity, bytes)
            : throw new JsonException("Retained selftest case artifact differs from its declared identity: " + role);
    }

    internal RetainedSelftestArtifact ReadTensorPack(string role)
    {
        return ReadArtifact(role, "kamerton:tensorpack:1.0", "application/vnd.kamerton.tensorpack.v1");
    }
}

/// <summary>
/// Owns detached authenticated source bytes; callers receive independent copies or read-only streams.
/// </summary>
internal sealed class RetainedSelftestArtifact
{
    private readonly byte[] bytes;

    internal RetainedSelftestArtifact(ArtifactReference identity, byte[] bytes)
    {
        SnapshotJson.RequireDigest(identity.Sha256);
        SnapshotJson.RequireCount(identity.ByteCount);
        if (
            (ulong)bytes.LongLength != ulong.Parse(identity.ByteCount, CultureInfo.InvariantCulture)
            || Convert.ToHexStringLower(SHA256.HashData(bytes)) != identity.Sha256
        )
        {
            throw new JsonException("Retained artifact bytes must match their exact declared identity.");
        }
        Identity = identity;
        this.bytes = (byte[])bytes.Clone();
    }

    internal ArtifactReference Identity { get; }
    internal ulong ByteCount => (ulong)bytes.LongLength;

    internal byte[] CopyBytes()
    {
        return (byte[])bytes.Clone();
    }

    internal Stream OpenRead()
    {
        return new MemoryStream(bytes, writable: false);
    }
}
