using System;
using System.IO;

namespace Kamerton.RunnerSupport.InMemory;

/// <summary>One privately writable artifact, using the same store's chunks and aggregate byte budget.</summary>
internal sealed class InMemoryArtifactStage : IDisposable
{
    private readonly InMemoryStagedArtifactStore store;
    private readonly InMemoryArtifactBuffer buffer;
    private readonly string destination;
    private readonly ulong? exactByteCount;
    private bool opened;
    private bool disposed;
    private StagedArtifact? artifact;

    internal InMemoryArtifactStage(InMemoryStagedArtifactStore store, string destination, ulong? exactByteCount)
    {
        this.store = store;
        this.destination = Path.GetFullPath(destination);
        this.exactByteCount = exactByteCount;
        buffer = new InMemoryArtifactBuffer(store);
    }

    internal Stream OpenDestination()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (opened)
        {
            throw new InvalidOperationException("The in-memory artifact destination was already opened.");
        }

        Stream result = new InMemoryArtifactWriteStream(buffer, exactByteCount);
        opened = true;
        return result;
    }

    internal Stream OpenSource()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return buffer.OpenSource();
    }

    internal StagedArtifact Seal()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (artifact is not null)
        {
            throw new InvalidOperationException("The in-memory artifact is already sealed.");
        }

        artifact = store.SealBuffer(destination, buffer);
        return artifact;
    }

    public void Dispose()
    {
        if (!disposed)
        {
            disposed = true;
            if (artifact is not null)
            {
                _ = store.Delete(artifact);
            }
            else
            {
                buffer.Dispose();
            }
        }
    }
}

/// <summary>Forward-only bounded writer; an exact member must finish completely before it can reopen.</summary>
internal sealed class InMemoryArtifactWriteStream(InMemoryArtifactBuffer buffer, ulong? exactByteCount) : Stream
{
    private bool disposed;
    public override bool CanRead => false;
    public override bool CanSeek => false;
    public override bool CanWrite => !disposed;
    public override long Length => throw new NotSupportedException();
    public override long Position
    {
        get => checked((long)buffer.ByteCount);
        set => throw new NotSupportedException();
    }

    public override void Write(byte[] source, int offset, int count)
    {
        ArgumentNullException.ThrowIfNull(source);
        Write(source.AsSpan(offset, count));
    }

    public override void Write(ReadOnlySpan<byte> source)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (exactByteCount is ulong expected && (ulong)source.Length > expected - buffer.ByteCount)
        {
            throw new IOException("In-memory artifact member exceeds its exact staged extent.");
        }

        buffer.Write(source);
    }

    public override void Flush()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
    }

    public override int Read(byte[] destination, int offset, int count)
    {
        throw new NotSupportedException();
    }

    public override long Seek(long offset, SeekOrigin origin)
    {
        throw new NotSupportedException();
    }

    public override void SetLength(long value)
    {
        throw new NotSupportedException();
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing && !disposed)
        {
            disposed = true;
            if (exactByteCount is ulong expected && expected != buffer.ByteCount)
            {
                buffer.Dispose();
                throw new IOException("In-memory artifact member ended before its exact staged extent.");
            }

            buffer.CompleteWrite();
        }

        base.Dispose(disposing);
    }
}
