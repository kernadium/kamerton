using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;

namespace Kamerton.RunnerSupport.InMemory;

/// <summary>Private chunk storage charged to its one shared store before each write.</summary>
internal sealed class InMemoryArtifactBuffer : IDisposable
{
    internal const int ChunkByteCount = 64 * 1024;
    private readonly List<byte[]> chunks = [];
    private readonly InMemoryStagedArtifactStore store;
    private readonly IncrementalHash writtenHash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    private ulong reservedByteCount;
    private bool disposed;
    private string? writtenSha256;

    internal InMemoryArtifactBuffer(InMemoryStagedArtifactStore store)
    {
        this.store = store;
    }

    internal ulong ByteCount { get; private set; }

    internal void Write(ReadOnlySpan<byte> source)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (writtenSha256 is not null)
        {
            throw new InvalidOperationException("The in-memory artifact is already closed for writing.");
        }

        store.ReserveBytes(checked((ulong)source.Length));
        reservedByteCount += checked((ulong)source.Length);
        try
        {
            writtenHash.AppendData(source);
            while (!source.IsEmpty)
            {
                int chunkIndex = checked((int)(ByteCount / ChunkByteCount));
                int offset = checked((int)(ByteCount % ChunkByteCount));
                int count = Math.Min(source.Length, ChunkByteCount - offset);
                EnsureChunkCapacity(chunkIndex, offset + count);
                source[..count].CopyTo(chunks[chunkIndex].AsSpan(offset, count));
                ByteCount += checked((ulong)count);
                source = source[count..];
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    internal void CompleteWrite()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        writtenSha256 = Convert.ToHexStringLower(writtenHash.GetHashAndReset());
        writtenHash.Dispose();
    }

    private void EnsureChunkCapacity(int index, int required)
    {
        if (index == chunks.Count)
        {
            chunks.Add(new byte[required]);
        }
        else if (chunks[index].Length < required)
        {
            // Grow only the bounded tail chunk; never copy an entire artifact to transfer ownership.
            byte[] expanded = new byte[Math.Min(ChunkByteCount, Math.Max(required, chunks[index].Length * 2))];
            chunks[index].CopyTo(expanded, 0);
            chunks[index] = expanded;
        }
    }

    internal Stream OpenSource()
    {
        RequireReadable();
        return new InMemoryArtifactReadStream(this);
    }

    internal string VerifySha256()
    {
        RequireReadable();
        using IncrementalHash retainedHash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        ulong remaining = ByteCount;
        foreach (byte[] chunk in chunks)
        {
            int count = checked((int)Math.Min(remaining, (ulong)ChunkByteCount));
            retainedHash.AppendData(chunk, 0, count);
            remaining -= checked((ulong)count);
        }

        string observed = Convert.ToHexStringLower(retainedHash.GetHashAndReset());
        return string.Equals(observed, writtenSha256, StringComparison.Ordinal)
            ? observed
            : throw new IOException("Retained in-memory artifact bytes differ from the written identity.");
    }

    internal int Read(ulong position, Span<byte> destination)
    {
        RequireReadable();
        int total = checked((int)Math.Min((ulong)destination.Length, ByteCount - position));
        int remaining = total;
        while (remaining > 0)
        {
            int chunkIndex = checked((int)(position / ChunkByteCount));
            int offset = checked((int)(position % ChunkByteCount));
            int count = Math.Min(remaining, ChunkByteCount - offset);
            chunks[chunkIndex].AsSpan(offset, count).CopyTo(destination);
            position += checked((ulong)count);
            destination = destination[count..];
            remaining -= count;
        }

        return total;
    }

    public void Dispose()
    {
        if (!disposed)
        {
            disposed = true;
            chunks.Clear();
            writtenHash.Dispose();
            store.ReleaseBytes(reservedByteCount);
            reservedByteCount = 0;
        }
    }

    private void RequireReadable()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (writtenSha256 is null)
        {
            throw new InvalidOperationException("The in-memory artifact has not finished writing.");
        }
    }
}

/// <summary>A fresh read-only cursor; it does not own the containing checkpoint's storage.</summary>
internal sealed class InMemoryArtifactReadStream(InMemoryArtifactBuffer buffer) : Stream
{
    private ulong position;
    private bool disposed;

    public override bool CanRead => !disposed;
    public override bool CanSeek => false;
    public override bool CanWrite => false;
    public override long Length => checked((long)buffer.ByteCount);
    public override long Position
    {
        get => checked((long)position);
        set => throw new NotSupportedException();
    }

    public override int Read(byte[] destination, int offset, int count)
    {
        ArgumentNullException.ThrowIfNull(destination);
        return Read(destination.AsSpan(offset, count));
    }

    public override int Read(Span<byte> destination)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        int count = buffer.Read(position, destination);
        position += checked((ulong)count);
        return count;
    }

    public override void Flush()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
    }

    public override long Seek(long offset, SeekOrigin origin)
    {
        throw new NotSupportedException();
    }

    public override void SetLength(long value)
    {
        throw new NotSupportedException();
    }

    public override void Write(byte[] source, int offset, int count)
    {
        throw new NotSupportedException();
    }

    protected override void Dispose(bool disposing)
    {
        disposed = true;
        base.Dispose(disposing);
    }
}
