using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TensorPack;

namespace Kamerton.TestSupport.StoredAnswerComparison;

/// <summary>Authenticated stored-answer case loaded from KAMERTON_ANSWERS_ROOT.</summary>
internal sealed record StoredAnswerCase(
    string CaseId,
    string RosterId,
    string NumericMode,
    string ManifestRelativePath,
    ulong ManifestByteCount,
    string ManifestSha256,
    RetainedSelftestCase Fixture
);

/// <summary>
/// Authenticated reader for stored-answer suite and case manifests under KAMERTON_ANSWERS_ROOT.
/// Contains no numerical tolerance or calibration logic.
/// </summary>
internal sealed class StoredAnswerCaseCatalog
{
    private const string GoldensPrefix = "docs/evidence/goldens/v1/";
    private const uint TensorPackRecordLimit = 1024;

    private readonly Dictionary<string, StoredAnswerCase> casesByKey;

    private StoredAnswerCaseCatalog(
        string repositoryRoot,
        string sourceRoot,
        string goldensRoot,
        Dictionary<string, StoredAnswerCase> casesByKey
    )
    {
        RepositoryRoot = repositoryRoot;
        SourceRoot = sourceRoot;
        GoldensRoot = goldensRoot;
        this.casesByKey = casesByKey;
    }

    internal string RepositoryRoot { get; }

    internal string SourceRoot { get; }

    internal string GoldensRoot { get; }

    internal static StoredAnswerCaseCatalog LoadDefault()
    {
        string repository = FindRepositoryRoot();
        string source = ResolveSourceRoot(repository);
        string answers = ResolveAnswersRoot(repository);
        string goldens = RequireRegularDirectoryPath(answers, "docs", "evidence", "goldens", "v1");
        Dictionary<string, StoredAnswerCase> loadedCases = LoadSuiteCases(source, goldens);
        return new StoredAnswerCaseCatalog(repository, source, goldens, loadedCases);
    }

    internal StoredAnswerCase GetCase(string rosterId, string numericMode)
    {
        string key = CaseKey(rosterId, numericMode);
        if (!casesByKey.TryGetValue(key, out StoredAnswerCase? entry))
        {
            throw new InvalidDataException($"Stored-answer suite lacks case ({rosterId}, {numericMode}).");
        }

        return entry;
    }

    internal byte[] ReadRetainedGoldenObject(string digest)
    {
        return ReadGoldenObject(GoldensRoot, digest);
    }

    internal static byte[] ReadVerifiedSnapshotBytes(SnapshotArtifactSource source)
    {
        long position = source.Source.Position;
        try
        {
            source.Source.Position = 0;
            byte[] bytes = new byte[checked((int)source.ByteCount)];
            source.Source.ReadExactly(bytes);
            if (
                !string.Equals(
                    Convert.ToHexStringLower(SHA256.HashData(bytes)),
                    source.Sha256,
                    StringComparison.Ordinal
                )
            )
            {
                throw new InvalidDataException("Native capture changed before canonical judging.");
            }

            return bytes;
        }
        finally
        {
            source.Source.Position = position;
        }
    }

    internal static List<string> ReadPersistedRoleNames(StoredAnswerCase scenario, string artifactRole)
    {
        RetainedSelftestArtifact artifact = scenario.Fixture.ReadTensorPack(artifactRole);
        byte[] bytes = artifact.CopyBytes();
        TensorPackRecord[] records = TensorPackCodec.ReadTensorPack(
            bytes,
            artifact.Identity.Sha256,
            new TensorPackResourceBudget(artifact.ByteCount, TensorPackRecordLimit, artifact.ByteCount)
        );
        List<string> names = [with(records.Length)];
        foreach (TensorPackRecord record in records)
        {
            names.Add(record.Name);
        }

        return names;
    }

    internal static byte[] ReadAllBytes(Stream source)
    {
        using (source)
        using (MemoryStream buffer = new())
        {
            source.CopyTo(buffer);
            return buffer.ToArray();
        }
    }

    private static Dictionary<string, StoredAnswerCase> LoadSuiteCases(string sourceRoot, string goldensRoot)
    {
        byte[] statusBytes = ReadContainedRegularFile(
            sourceRoot,
            Path.Combine("spec", "canonical-reference-status.json")
        );
        using JsonDocument statusDocument = JsonDocument.Parse(statusBytes);
        JsonElement status = statusDocument.RootElement;
        SelftestComparisonRecords.RequireText(status.GetProperty("schema"), "kamerton.canonical-reference-status/v1");
        JsonElement suiteReference = status.GetProperty("suite_manifest");
        string suitePath = SelftestComparisonRecords.Text(suiteReference.GetProperty("path"));
        if (!suitePath.StartsWith(GoldensPrefix, StringComparison.Ordinal))
        {
            throw new InvalidDataException("Suite manifest path lies outside docs/evidence/goldens/v1/.");
        }

        ulong suiteByteCount = suiteReference.GetProperty("byte_count").GetUInt64();
        string suiteSha256 = SelftestComparisonRecords.Text(suiteReference.GetProperty("sha256"));
        string relativeSuite = suitePath[GoldensPrefix.Length..];
        byte[] suiteBytes = ReadAuthenticatedRegularFile(goldensRoot, relativeSuite, suiteByteCount, suiteSha256);
        using JsonDocument suiteDocument = JsonDocument.Parse(suiteBytes);
        Dictionary<string, StoredAnswerCase> cases = [with(StringComparer.Ordinal)];
        foreach (JsonElement entry in suiteDocument.RootElement.GetProperty("cases").EnumerateArray())
        {
            StoredAnswerCase loaded = LoadSingleCase(goldensRoot, entry);
            cases.Add(CaseKey(loaded.RosterId, loaded.NumericMode), loaded);
        }

        return cases;
    }

    private static StoredAnswerCase LoadSingleCase(string goldensRoot, JsonElement entry)
    {
        string rosterId = SelftestComparisonRecords.Text(entry.GetProperty("roster_id"));
        string numericMode = SelftestComparisonRecords.Text(entry.GetProperty("numeric_mode"));
        JsonElement manifestReference = entry.GetProperty("manifest");
        string sha256 = SelftestComparisonRecords.Text(manifestReference.GetProperty("sha256"));
        ulong byteCount = ulong.Parse(
            SelftestComparisonRecords.Text(manifestReference.GetProperty("byte_count")),
            CultureInfo.InvariantCulture
        );
        string relativePath = SelftestComparisonRecords.Text(manifestReference.GetProperty("path"));
        string expectedRelative = $"objects/sha256/{sha256[..2]}/{sha256}";
        if (!string.Equals(relativePath, expectedRelative, StringComparison.Ordinal))
        {
            throw new InvalidDataException("Case manifest path is not its CAS address.");
        }

        byte[] manifestPayload = ReadAuthenticatedRegularFile(goldensRoot, relativePath, byteCount, sha256);
        RetainedSelftestCase fixture = RetainedSelftestCase.Authenticate(manifestPayload, byteCount, sha256, digest =>
            ReadGoldenObject(goldensRoot, digest)
        );
        if (!string.Equals(fixture.NumericMode, numericMode, StringComparison.Ordinal))
        {
            throw new InvalidDataException("Case manifest numeric mode disagrees with suite entry.");
        }

        return new StoredAnswerCase(fixture.CaseId, rosterId, numericMode, relativePath, byteCount, sha256, fixture);
    }

    private static byte[] ReadGoldenObject(string goldensRoot, string digest)
    {
        SnapshotJson.RequireDigest(digest);
        string relativePath = $"objects/sha256/{digest[..2]}/{digest}";
        byte[] bytes = ReadContainedRegularFile(goldensRoot, relativePath);
        if (!string.Equals(Convert.ToHexStringLower(SHA256.HashData(bytes)), digest, StringComparison.Ordinal))
        {
            throw new InvalidDataException($"Golden CAS object digest differs: {digest}");
        }

        return bytes;
    }

    private static string FindRepositoryRoot()
    {
        for (
            DirectoryInfo? directory = new(AppContext.BaseDirectory);
            directory is not null;
            directory = directory.Parent
        )
        {
            if (
                File.Exists(Path.Combine(directory.FullName, "spec", "decisions", "TOL-001.json"))
                && File.Exists(Path.Combine(directory.FullName, "spec", "canonical-reference-status.json"))
            )
            {
                return directory.FullName;
            }
        }

        throw new DirectoryNotFoundException("Repository root containing spec/decisions/TOL-001.json was not found.");
    }

    private static string ResolveSourceRoot(string defaultRoot)
    {
        string? configured = Environment.GetEnvironmentVariable("KAMERTON_TEST_TOLERANCE_SOURCE_ROOT");
        return configured is null ? defaultRoot : RequireRegularDirectory(Path.GetFullPath(configured));
    }

    private static string ResolveAnswersRoot(string defaultRoot)
    {
        string? configured = Environment.GetEnvironmentVariable("KAMERTON_ANSWERS_ROOT");
        if (configured is null)
        {
            return defaultRoot;
        }

        if (configured.Length == 0 || !Path.IsPathFullyQualified(configured))
        {
            throw new InvalidOperationException("KAMERTON_ANSWERS_ROOT must name an absolute answer directory.");
        }

        return RequireRegularDirectory(configured);
    }

    private static string RequireRegularDirectory(string directoryPath)
    {
        DirectoryInfo info = new(directoryPath);
        if (!info.Exists || info.LinkTarget is not null || (info.Attributes & FileAttributes.ReparsePoint) != 0)
        {
            throw new DirectoryNotFoundException($"Required non-symlink directory is unavailable: {directoryPath}");
        }

        return info.FullName;
    }

    private static string RequireRegularDirectoryPath(string rootDirectory, params string[] segments)
    {
        string current = RequireRegularDirectory(rootDirectory);
        foreach (string segment in segments)
        {
            if (
                segment.Length == 0
                || segment is "." or ".."
                || segment.Contains('/', StringComparison.Ordinal)
                || segment.Contains('\\', StringComparison.Ordinal)
            )
            {
                throw new InvalidDataException($"Path segment escapes allowed root: {segment}");
            }

            current = RequireRegularDirectory(Path.Combine(current, segment));
        }

        return current;
    }

    private static byte[] ReadContainedRegularFile(string rootDirectory, string relativePath)
    {
        string normalizedRoot = Path.GetFullPath(RequireRegularDirectory(rootDirectory));
        string[] segments = relativePath.Split(['/', '\\'], StringSplitOptions.None);
        if (segments.Length == 0)
        {
            throw new InvalidDataException("Retained relative path must not be empty.");
        }

        string current = normalizedRoot;
        for (int index = 0; index < segments.Length; index++)
        {
            string segment = segments[index];
            if (segment.Length == 0 || segment is "." or "..")
            {
                throw new InvalidDataException($"Retained relative path escapes allowed root: {relativePath}");
            }

            current = Path.Combine(current, segment);
            if (index < segments.Length - 1)
            {
                current = RequireRegularDirectory(current);
            }
            else
            {
                FileInfo info = new(current);
                if (!info.Exists || info.LinkTarget is not null || (info.Attributes & FileAttributes.ReparsePoint) != 0)
                {
                    throw new FileNotFoundException($"Required regular non-symlink file is unavailable: {current}");
                }
            }
        }

        string fullTarget = Path.GetFullPath(current);
        string rootWithSeparator = normalizedRoot.EndsWith(Path.DirectorySeparatorChar, StringComparison.Ordinal)
            ? normalizedRoot
            : normalizedRoot + Path.DirectorySeparatorChar;
        if (!fullTarget.StartsWith(rootWithSeparator, StringComparison.Ordinal))
        {
            throw new InvalidDataException($"Retained file escapes allowed root: {relativePath}");
        }

        return File.ReadAllBytes(fullTarget);
    }

    private static byte[] ReadAuthenticatedRegularFile(
        string rootDirectory,
        string relativePath,
        ulong expectedByteCount,
        string expectedSha256
    )
    {
        SnapshotJson.RequireDigest(expectedSha256);
        byte[] bytes = ReadContainedRegularFile(rootDirectory, relativePath);
        if (
            (ulong)bytes.LongLength != expectedByteCount
            || !string.Equals(
                Convert.ToHexStringLower(SHA256.HashData(bytes)),
                expectedSha256,
                StringComparison.Ordinal
            )
        )
        {
            throw new InvalidDataException($"Authenticated file bytes differ from declared identity: {relativePath}");
        }

        return bytes;
    }

    private static string CaseKey(string rosterId, string numericMode)
    {
        return string.Join('\0', rosterId, numericMode);
    }
}
