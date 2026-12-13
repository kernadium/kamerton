using System;
using System.Collections.Generic;
using System.IO;

namespace Kamerton.RunnerSupport.InMemory;

/// <summary>
/// Portable bounded in-memory implementation of the staged-artifact-store contract.
/// Callers must choose an explicit retained-byte budget; oversized staging refuses before reading.
/// </summary>
internal sealed class InMemoryStagedArtifactStore : IStagedArtifactStore
{
    private readonly object storeIdentity = new();
    private readonly Dictionary<string, MemoryArtifactState> published;
    private readonly ulong maximumRetainedByteCount;
    private ulong retainedByteCount;

    internal InMemoryStagedArtifactStore(ulong maximumRetainedByteCount)
    {
        if (maximumRetainedByteCount == 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(maximumRetainedByteCount),
                "The retained-byte budget must be positive."
            );
        }

        this.maximumRetainedByteCount = maximumRetainedByteCount;
        published = [with(NativePathComparer())];
    }

    public StagedArtifact Stage(string destination, Stream source, ulong byteCount, string artifactName)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (!source.CanRead)
        {
            throw new ArgumentException("Artifact source must be readable.", nameof(source));
        }

        InMemoryArtifactStage stage = CreateStage(destination, byteCount);
        try
        {
            using (Stream target = stage.OpenDestination())
            {
                CopyExact(source, target, byteCount, artifactName);
            }

            return stage.Seal();
        }
        catch
        {
            stage.Dispose();
            throw;
        }
    }

    internal InMemoryArtifactStage CreateStage(string destination, ulong? exactByteCount = null)
    {
        if (exactByteCount is ulong expected)
        {
            RequireCapacity(expected);
        }

        return new InMemoryArtifactStage(this, destination, exactByteCount);
    }

    internal void ReserveBytes(ulong byteCount)
    {
        RequireCapacity(byteCount);
        retainedByteCount += byteCount;
    }

    internal void ReleaseBytes(ulong byteCount)
    {
        retainedByteCount -= byteCount;
    }

    internal StagedArtifact SealBuffer(string destination, InMemoryArtifactBuffer buffer)
    {
        string sha256 = buffer.VerifySha256();
        return new StagedArtifact(
            storeIdentity,
            new MemoryArtifactState(buffer),
            destination,
            buffer.ByteCount,
            sha256
        );
    }

    public void Preflight(StagedArtifact artifact)
    {
        MemoryArtifactState state = RequireState(artifact);
        RequireStaged(state);
        if (published.ContainsKey(artifact.Destination))
        {
            throw new ArtifactWriteException(
                ArtifactWriteException.OutputAlreadyExists,
                "Artifact destination must be fresh."
            );
        }
    }

    public void Publish(StagedArtifact artifact)
    {
        MemoryArtifactState state = RequireState(artifact);
        RequireStaged(state);
        if (!published.TryAdd(artifact.Destination, state))
        {
            throw new ArtifactWriteException(
                ArtifactWriteException.OutputAlreadyExists,
                "Artifact destination must be fresh."
            );
        }

        state.Location = ArtifactLocation.Published;
    }

    public StagedArtifactDeleteResult Delete(StagedArtifact artifact)
    {
        MemoryArtifactState state = RequireState(artifact);
        switch (state.Location)
        {
            case ArtifactLocation.Staged:
                Release(state);
                return StagedArtifactDeleteResult.StagedRemoved;
            case ArtifactLocation.Published:
                if (
                    !published.TryGetValue(artifact.Destination, out MemoryArtifactState? current)
                    || !ReferenceEquals(current, state)
                )
                {
                    throw new IOException("Published artifact no longer matches the transaction-owned identity.");
                }

                published.Remove(artifact.Destination);
                Release(state);
                return StagedArtifactDeleteResult.PublishedRemoved;
            case ArtifactLocation.Deleted:
                return StagedArtifactDeleteResult.AlreadyAbsent;
            default:
                throw new InvalidOperationException("Unknown staged-artifact location.");
        }
    }

    internal bool ContainsPublished(string destination)
    {
        return published.ContainsKey(Path.GetFullPath(destination));
    }

    internal void CopyPublishedTo(string destination, Stream target)
    {
        ArgumentNullException.ThrowIfNull(target);
        if (!target.CanWrite)
        {
            throw new ArgumentException("Published-artifact target must be writable.", nameof(target));
        }

        if (!published.TryGetValue(Path.GetFullPath(destination), out MemoryArtifactState? state))
        {
            throw new FileNotFoundException("Published in-memory artifact was not found.");
        }

        using Stream source = state.Buffer.OpenSource();
        source.CopyTo(target, InMemoryArtifactBuffer.ChunkByteCount);
    }

    private MemoryArtifactState RequireState(StagedArtifact artifact)
    {
        ArgumentNullException.ThrowIfNull(artifact);
        return
            ReferenceEquals(artifact.StoreIdentity, storeIdentity) && artifact.StoreState is MemoryArtifactState state
            ? state
            : throw new ArgumentException("The staged artifact belongs to a different store.", nameof(artifact));
    }

    private static void RequireStaged(MemoryArtifactState state)
    {
        if (state.Location != ArtifactLocation.Staged)
        {
            throw new InvalidOperationException("The artifact is no longer staged.");
        }
    }

    private static void Release(MemoryArtifactState state)
    {
        state.Buffer.Dispose();
        state.Location = ArtifactLocation.Deleted;
    }

    private static void CopyExact(Stream source, Stream target, ulong byteCount, string artifactName)
    {
        byte[] chunk = new byte[InMemoryArtifactBuffer.ChunkByteCount];
        ulong remaining = byteCount;
        while (remaining > 0)
        {
            int count = source.Read(chunk, 0, checked((int)Math.Min(remaining, (ulong)chunk.Length)));
            if (count == 0)
            {
                throw new IOException($"Output {artifactName} has the wrong byte count.");
            }

            target.Write(chunk, 0, count);
            remaining -= checked((ulong)count);
        }

        if (source.ReadByte() != -1)
        {
            throw new IOException($"Output {artifactName} has the wrong byte count.");
        }
    }

    private void RequireCapacity(ulong byteCount)
    {
        if (byteCount > maximumRetainedByteCount - retainedByteCount)
        {
            throw new ArtifactWriteException(
                ArtifactWriteException.OutputResourceLimitExceeded,
                "Artifact staging exceeds the configured in-memory retained-byte budget."
            );
        }
    }

    private static StringComparer NativePathComparer()
    {
        return OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal;
    }

    private sealed class MemoryArtifactState(InMemoryArtifactBuffer buffer)
    {
        internal InMemoryArtifactBuffer Buffer { get; } = buffer;

        internal ArtifactLocation Location { get; set; } = ArtifactLocation.Staged;
    }

    private enum ArtifactLocation
    {
        Staged,
        Published,
        Deleted,
    }
}
