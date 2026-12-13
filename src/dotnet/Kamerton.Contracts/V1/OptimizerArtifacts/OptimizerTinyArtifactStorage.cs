using System;
using System.IO;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.Streams;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>One exact in-memory member used only by the tiny whole-byte adapter.</summary>
internal sealed class OptimizerTinyMemoryStageMember : IOptimizerBoundedByteSink, IDisposable
{
    private readonly MemoryStream storage;
    private bool destinationOpened;
    private bool disposed;
    private bool writeCompleted;

    internal OptimizerTinyMemoryStageMember(ulong byteCount)
    {
        ByteCount = byteCount;
        storage = new MemoryStream(checked((int)byteCount));
    }

    public ulong ByteCount { get; }

    internal bool IsSealed { get; private set; }

    public Stream OpenDestination()
    {
        if (destinationOpened)
        {
            throw new InvalidOperationException("Optimizer artifact destination was already opened.");
        }

        destinationOpened = true;
        return new OptimizerTinyExactMemoryWriteStream(this, storage, ByteCount);
    }

    internal PayloadIdentity Seal()
    {
        if (!writeCompleted || IsSealed)
        {
            throw new InvalidOperationException("Optimizer artifact member is not ready for sealing.");
        }

        using Stream source = OpenSource();
        byte[] digest = SHA256.HashData(source);
        IsSealed = true;
        return new PayloadIdentity(ByteCount, Convert.ToHexStringLower(digest));
    }

    internal OptimizerMemoryBoundedByteSource CaptureSource()
    {
        _ =
            IsSealed && !disposed
                ? true
                : throw new InvalidOperationException("Optimizer in-memory stage is not available for capture.");
        return OptimizerMemoryBoundedByteSource.TakeOwnership(storage.ToArray());
    }

    internal void MarkWriteCompleted()
    {
        writeCompleted = true;
    }

    public void Dispose()
    {
        if (disposed)
        {
            return;
        }

        if (storage.TryGetBuffer(out ArraySegment<byte> segment) && segment.Array is not null)
        {
            Array.Clear(segment.Array);
        }

        storage.Dispose();
        disposed = true;
    }

    private MemoryStream OpenSource()
    {
        if (!writeCompleted)
        {
            throw new InvalidOperationException("Optimizer artifact member has not been completely written.");
        }

        _ = storage.TryGetBuffer(out ArraySegment<byte> segment)
            ? segment
            : throw new InvalidOperationException("Optimizer in-memory stage has no readable buffer.");
        return new MemoryStream(
            segment.Array!,
            segment.Offset,
            checked((int)ByteCount),
            writable: false,
            publiclyVisible: false
        );
    }
}

/// <summary>Exact-length writer for one bounded in-memory member.</summary>
internal sealed class OptimizerTinyExactMemoryWriteStream : BoundedWriteOnlyStream
{
    private readonly OptimizerTinyMemoryStageMember owner;
    private readonly MemoryStream storage;

    internal OptimizerTinyExactMemoryWriteStream(
        OptimizerTinyMemoryStageMember owner,
        MemoryStream storage,
        ulong byteCount
    )
        : base(byteCount)
    {
        this.owner = owner;
        this.storage = storage;
    }

    public override void Flush()
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        storage.Flush();
    }

    protected override void WriteRange(ulong byteOffset, ReadOnlySpan<byte> buffer)
    {
        storage.Write(buffer);
    }

    protected override IOException CreateOverflowException()
    {
        return new IOException("Optimizer artifact member exceeds its exact staged extent.");
    }

    protected override IOException CreateUnderwriteException()
    {
        return new IOException("Optimizer artifact member ended before its exact staged extent.");
    }

    protected override void OnCompleted()
    {
        storage.Flush();
        owner.MarkWriteCompleted();
    }
}
