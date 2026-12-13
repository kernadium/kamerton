using System;
using System.IO;

namespace Kamerton.Contracts.V1.Streams;

/// <summary>Forward-only nonseekable read stream bounded to an exact payload extent.</summary>
internal abstract class BoundedReadOnlyStream(ulong byteCount, bool enforceDisposed) : Stream
{
    private bool disposed;
    private ulong position;

    protected ulong ByteCount => byteCount;

    protected bool IsDisposed => disposed;

    public override bool CanRead => !enforceDisposed || !disposed;

    public override bool CanSeek => false;

    public override bool CanWrite => false;

    public override long Length => throw new NotSupportedException();

    public override long Position
    {
        get => checked((long)position);
        set => throw new NotSupportedException();
    }

    public override int Read(byte[] buffer, int offset, int count)
    {
        ArgumentNullException.ThrowIfNull(buffer);
        return Read(buffer.AsSpan(offset, count));
    }

    public override int Read(Span<byte> buffer)
    {
        if (enforceDisposed)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
        }

        if (position >= byteCount || buffer.IsEmpty)
        {
            return 0;
        }

        int requested = checked((int)Math.Min((ulong)buffer.Length, byteCount - position));
        ReadRange(position, buffer[..requested]);
        position += checked((ulong)requested);
        return requested;
    }

    protected abstract void ReadRange(ulong byteOffset, Span<byte> destination);

    public override void Flush() { }

    protected override void Dispose(bool disposing)
    {
        disposed = true;
        base.Dispose(disposing);
    }

    public override long Seek(long offset, SeekOrigin origin)
    {
        throw new NotSupportedException();
    }

    public override void SetLength(long value)
    {
        throw new NotSupportedException();
    }

    public override void Write(byte[] buffer, int offset, int count)
    {
        throw new NotSupportedException();
    }
}
