using System;
using System.IO;
using System.Runtime.ExceptionServices;
using System.Security.Cryptography;

namespace Kamerton.RunnerSupport;

/// <summary>Owns bounded filesystem staging and exact byte-identity authentication.</summary>
internal static class FileSystemArtifactBytes
{
    // A fixed transfer buffer bounds working memory independently of artifact extent.
    private const int TransferBufferByteCount = 64 * 1024;

    // Sixteen atomic create attempts provide bounded recovery from random-name collisions.
    private const int StagingNameAttemptCount = 16;

    internal static (string StagedPath, string Sha256) StageVerifiedSibling(
        string destination,
        Stream source,
        ulong byteCount,
        string artifactName,
        Action<string> removeFailedStage
    )
    {
        (string stagedPath, FileStream destinationStream) = CreateSibling(destination);
        try
        {
            string sha256;
            using (destinationStream)
            {
                sha256 = CopyExactSource(destinationStream, source, byteCount, artifactName);
            }

            Verify(stagedPath, byteCount, sha256, artifactName);
            return (stagedPath, sha256);
        }
        catch (Exception sourceError)
        {
            try
            {
                removeFailedStage(stagedPath);
            }
            catch (Exception cleanupError)
            {
                throw new ArtifactWriteException(
                    ArtifactWriteException.OutputCleanupFailed,
                    $"Artifact staging failed; manual recovery is required for: {stagedPath}.",
                    new AggregateException(sourceError, cleanupError),
                    manualRecoveryPaths: [stagedPath]
                );
            }

            ExceptionDispatchInfo.Capture(sourceError).Throw();
            throw new InvalidOperationException("Unreachable artifact-staging path.");
        }
    }

    internal static void AuthenticateExactPath(string path, StagedArtifact artifact)
    {
        FileInfo file = new(path);
        if (!file.Exists)
        {
            throw new IOException("Artifact path is absent or is not a regular file.");
        }

        if (file.LinkTarget is not null)
        {
            throw new IOException("Artifact path was replaced by a symbolic link.");
        }

        using FileStream stream = new(
            path,
            new FileStreamOptions
            {
                Access = FileAccess.Read,
                BufferSize = TransferBufferByteCount,
                Mode = FileMode.Open,
                Options = FileOptions.SequentialScan,
                Share = FileShare.Read,
            }
        );
        string observedSha256 = ArtifactPath.HashExactBytes(
            stream,
            artifact.ByteCount,
            "artifact_identity_reauthentication"
        );
        if (!string.Equals(observedSha256, artifact.Sha256, StringComparison.Ordinal))
        {
            throw new IOException("Artifact SHA-256 no longer matches its staged identity.");
        }
    }

    private static string CopyExactSource(FileStream destination, Stream source, ulong byteCount, string artifactName)
    {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = new byte[TransferBufferByteCount];
        ulong remaining = byteCount;
        while (remaining > 0)
        {
            int requested = (int)Math.Min(remaining, (ulong)buffer.Length);
            int read = source.Read(buffer, 0, requested);
            if (read == 0)
            {
                throw new IOException($"Output {artifactName} has the wrong byte count.");
            }

            destination.Write(buffer, 0, read);
            hash.AppendData(buffer, 0, read);
            remaining -= (ulong)read;
        }

        if (source.ReadByte() != -1)
        {
            throw new IOException($"Output {artifactName} has the wrong byte count.");
        }

        destination.Flush(flushToDisk: true);
        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }

    private static void Verify(string stagedPath, ulong byteCount, string expectedSha256, string artifactName)
    {
        using FileStream staged = new(
            stagedPath,
            new FileStreamOptions
            {
                Access = FileAccess.Read,
                BufferSize = TransferBufferByteCount,
                Mode = FileMode.Open,
                Options = FileOptions.SequentialScan,
                Share = FileShare.Read,
            }
        );
        string observedSha256 = ArtifactPath.HashExactBytes(staged, byteCount, artifactName);
        if (!string.Equals(observedSha256, expectedSha256, StringComparison.Ordinal))
        {
            throw new IOException($"Staged output {artifactName} SHA-256 does not match.");
        }
    }

    private static (string StagedPath, FileStream Stream) CreateSibling(string destination)
    {
        for (int attempt = 0; attempt < StagingNameAttemptCount; attempt++)
        {
            string candidate = $"{destination}.{Path.GetRandomFileName()}.tmp";
            try
            {
                FileStream stream = new(
                    candidate,
                    new FileStreamOptions
                    {
                        Access = FileAccess.Write,
                        BufferSize = TransferBufferByteCount,
                        Mode = FileMode.CreateNew,
                        Options = FileOptions.SequentialScan,
                        Share = FileShare.None,
                    }
                );
                return (candidate, stream);
            }
            catch (IOException) when (File.Exists(candidate) || Directory.Exists(candidate))
            {
                continue;
            }
        }

        throw new ArtifactWriteException(
            ArtifactWriteException.OutputCommitFailed,
            "Could not allocate a fresh temporary sibling."
        );
    }

    internal static void RemoveFailedStage(string path)
    {
        FileAttributes attributes;
        try
        {
            attributes = File.GetAttributes(path);
        }
        catch (FileNotFoundException)
        {
            return;
        }
        catch (DirectoryNotFoundException)
        {
            return;
        }

        if ((attributes & (FileAttributes.Directory | FileAttributes.ReparsePoint)) != 0 || !File.Exists(path))
        {
            throw new ArtifactWriteException(
                ArtifactWriteException.OutputCleanupFailed,
                $"The failed staging path was replaced by a non-regular entry: {path}.",
                manualRecoveryPaths: [path]
            );
        }

        File.Delete(path);
    }
}
