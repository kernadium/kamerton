using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport;

internal static partial class ArtifactPath
{
    // A fixed buffer bounds working memory while exact-length hashing permits large model artifacts.
    private const int HashBufferByteCount = 64 * 1024;
    private static readonly StringComparer NativePathComparer = OperatingSystem.IsWindows()
        ? StringComparer.OrdinalIgnoreCase
        : StringComparer.Ordinal;

    internal static ArtifactPublicationPlan ResolveOutputPlan(
        string requestPath,
        string reportPath,
        EngineRequest request
    )
    {
        string requestDirectory = Path.GetDirectoryName(Path.GetFullPath(requestPath))
            ?? throw new IOException("Request path has no parent directory.");
        string outputDirectory = Resolve(requestDirectory, request.OutputDirectory);
        if (!Directory.Exists(outputDirectory))
        {
            throw new IOException("Request output_directory does not exist.");
        }

        RejectSymbolicLinks(outputDirectory);
        string reportDestination = RequireContainedOutput(Path.GetFullPath(reportPath), outputDirectory, "report");
        HashSet<string> outputPaths = [with(NativePathComparer), reportDestination];
        HashSet<string> outputNames = [with(StringComparer.Ordinal)];
        List<ArtifactPublicationTarget> targets = [];
        foreach (OutputDeclaration? output in request.ExpectedOutputs)
        {
            ArgumentNullException.ThrowIfNull(output);
            ValidateArtifactIdentity(output.ContractId, output.MediaType, output.Path, output.Name);
            if (!outputNames.Add(output.Name))
            {
                throw new ArgumentException("Output names must be unique.");
            }

            string path = RequireContainedOutput(Resolve(requestDirectory, output.Path), outputDirectory, output.Name);
            if (!outputPaths.Add(path))
            {
                throw new ArgumentException("Report and expected output paths must be distinct.");
            }

            targets.Add(new ArtifactPublicationTarget(output, path));
        }

        return new ArtifactPublicationPlan(outputDirectory, reportDestination, targets);
    }

    internal static void AuthenticateInputs(string requestPath, EngineRequest request)
    {
        string requestDirectory = Path.GetDirectoryName(Path.GetFullPath(requestPath))
            ?? throw new IOException("Request path has no parent directory.");
        foreach (ArtifactReference? input in request.Inputs)
        {
            ArgumentNullException.ThrowIfNull(input);
            ValidateInput(requestDirectory, input);
        }
    }

    /// <summary>Captures bounded metadata and authenticates the exact bytes returned to its decoder.</summary>
    internal static byte[] ReadAuthenticatedMetadata(string requestPath, ArtifactReference input)
    {
        string directory = Path.GetDirectoryName(Path.GetFullPath(requestPath))
            ?? throw new IOException("Request path has no parent directory.");
        ulong count = ParseByteCount(input.ByteCount, input.Name);
        if (count is 0 or > RunnerRequestMechanics.MaximumRequestByteCount)
        {
            throw new IOException("Input metadata exceeds the implementation resource budget.");
        }

        using FileStream stream = OpenInput(directory, input);
        byte[] bytes = RunnerRequestMechanics.ReadDeclaredRequestBytes(stream, checked((long)count));
        string digest = Convert.ToHexStringLower(SHA256.HashData(bytes));
        return string.Equals(digest, input.Sha256, StringComparison.Ordinal)
            ? bytes
            : throw new IOException($"Input {input.Name} SHA-256 does not match.");
    }

    internal static void ValidatePublicationDestination(string destination, string outputDirectory)
    {
        RequireContainedOutput(destination, outputDirectory, "artifact");
    }

    private static void ValidateInput(string requestDirectory, ArtifactReference input)
    {
        using FileStream stream = OpenInput(requestDirectory, input);
        string digest = HashExactBytes(stream, ParseByteCount(input.ByteCount, input.Name), input.Name);
        if (!string.Equals(digest, input.Sha256, StringComparison.Ordinal))
        {
            throw new IOException($"Input {input.Name} SHA-256 does not match.");
        }
    }

    private static FileStream OpenInput(string requestDirectory, ArtifactReference input)
    {
        ValidateArtifactIdentity(input.ContractId, input.MediaType, input.Path, input.Name);
        ulong byteCount = ParseByteCount(input.ByteCount, input.Name);
        if (byteCount == 0)
        {
            throw new ArgumentException($"Input {input.Name} artifact class requires a positive byte count.");
        }

        if (!HexDigestFormat.IsLowerSha256(input.Sha256))
        {
            throw new ArgumentException($"Input {input.Name} has invalid byte identity.");
        }

        string path = Resolve(requestDirectory, input.Path);
        RejectSymbolicLinks(path);
        FileInfo file = new(path);
        if (!file.Exists)
        {
            throw new IOException($"Input {input.Name} is missing.");
        }
        // This stat check rejects zero-extent FIFOs/devices before open. It is not a file-type
        // proof or stat/open race closure: the harness-owned directory is in the same trust domain.
        return (ulong)file.Length == byteCount
            ? file.OpenRead()
            : throw new IOException($"Input {input.Name} has the wrong byte count.");
    }

    internal static string HashExactBytes(Stream stream, ulong expectedByteCount, string artifactName)
    {
        if (!stream.CanRead)
        {
            throw new ArgumentException($"Input {artifactName} has invalid byte identity.");
        }

        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = new byte[HashBufferByteCount];
        ulong remaining = expectedByteCount;
        while (remaining > 0)
        {
            int requested = (int)Math.Min(remaining, (ulong)buffer.Length);
            int read = stream.Read(buffer, 0, requested);
            if (read == 0)
            {
                throw new IOException($"Input {artifactName} has the wrong byte count.");
            }

            hash.AppendData(buffer, 0, read);
            remaining -= (ulong)read;
        }

        return stream.ReadByte() == -1
            ? Convert.ToHexStringLower(hash.GetHashAndReset())
            : throw new IOException($"Input {artifactName} has the wrong byte count.");
    }

    private static void ValidateArtifactIdentity(string contractId, string mediaType, string path, string name)
    {
        ValidateArtifactName(name, "artifact name");
        if (
            !ArtifactIdentitySyntax.IsContractId(contractId)
            || !ArtifactIdentitySyntax.IsMediaType(mediaType)
            || string.IsNullOrWhiteSpace(path)
        )
        {
            throw new ArgumentException("Artifact identity fields are not canonical.");
        }
    }

    internal static void ValidateArtifactName(string value, string label)
    {
        if (!ArtifactIdentitySyntax.IsName(value))
        {
            throw new ArgumentException($"{label} is not canonical.");
        }
    }

    internal static ulong ParseByteCount(string value, string artifactName)
    {
        bool canonical = !string.IsNullOrEmpty(value) && (value.Length == 1 || value[0] != '0');
        for (int characterIndex = 0; canonical && characterIndex < value.Length; characterIndex++)
        {
            canonical = value[characterIndex] is >= '0' and <= '9';
        }

        return canonical && ulong.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out ulong count)
            ? count
            : throw new ArgumentException($"Input {artifactName} has invalid byte identity.");
    }

    private static string RequireContainedOutput(string path, string outputDirectory, string role)
    {
        string fullPath = Path.GetFullPath(path);
        string fullOutputDirectory = Path.GetFullPath(outputDirectory);
        string relative = Path.GetRelativePath(fullOutputDirectory, fullPath);
        bool contained =
            !Path.IsPathRooted(relative)
            && relative != "."
            && relative != ".."
            && !relative.StartsWith($"..{Path.DirectorySeparatorChar}", StringComparison.Ordinal);
        if (!contained)
        {
            throw new ArgumentException($"{role} path escapes output_directory.");
        }

        RejectSymbolicLinks(Path.GetDirectoryName(fullPath) ?? fullOutputDirectory);
        return fullPath;
    }

    private static string Resolve(string requestDirectory, string declaredPath)
    {
        if (string.IsNullOrWhiteSpace(declaredPath))
        {
            throw new ArgumentException("Declared artifact paths must be nonempty.");
        }

        string candidate = Path.IsPathFullyQualified(declaredPath)
            ? declaredPath
            : Path.Combine(requestDirectory, declaredPath);
        return Path.GetFullPath(candidate);
    }

    private static void RejectSymbolicLinks(string path)
    {
        FileSystemInfo? current = File.Exists(path) ? new FileInfo(path) : new DirectoryInfo(Path.GetFullPath(path));
        while (current is not null)
        {
            if (current.Exists && current.LinkTarget is not null)
            {
                throw new IOException($"Artifact path traverses a symbolic link: {path}.");
            }

            current = current switch
            {
                FileInfo file => file.Directory,
                DirectoryInfo directory => directory.Parent,
                _ => null,
            };
        }
    }
}
