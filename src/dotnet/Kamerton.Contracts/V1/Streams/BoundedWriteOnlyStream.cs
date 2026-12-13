using System;
using System.IO;

namespace Kamerton.Contracts.V1.Streams;

/// <summary>Forward-only nonseekable write stream enforcing an exact payload extent.</summary>
internal abstract class BoundedWriteOnlyStream(ulong byteCount) : Stream
{
    private bool disposed;
    private ulong position;

    protected bool IsDisposed => disposed;

    public override bool CanRead => false;

    public override bool CanSeek => false;

    public override bool CanWrite => !disposed;

    public override long Length => throw new NotSupportedException();

    public override long Position
    {
        get => checked((long)position);
        set => throw new NotSupportedException();
    }

    public override void Flush() { }

    public override void Write(byte[] buffer, int offset, int count)
    {
        ArgumentNullException.ThrowIfNull(buffer);
        Write(buffer.AsSpan(offset, count));
    }

    public override void Write(ReadOnlySpan<byte> buffer)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if ((ulong)buffer.Length > byteCount - position)
        {
            throw CreateOverflowException();
        }

        WriteRange(position, buffer);
        position += checked((ulong)buffer.Length);
    }

    protected abstract void WriteRange(ulong byteOffset, ReadOnlySpan<byte> buffer);

    protected abstract IOException CreateOverflowException();

    protected virtual IOException CreateUnderwriteException()
    {
        return new IOException("Stream ended before its declared extent.");
    }

    protected virtual void OnUnderwrite()
    {
        throw CreateUnderwriteException();
    }

    protected virtual void OnCompleted() { }

    protected override void Dispose(bool disposing)
    {
        if (disposing && !disposed)
        {
            disposed = true;
            if (position != byteCount)
            {
                OnUnderwrite();
            }
            else
            {
                OnCompleted();
            }
        }

        base.Dispose(disposing);
    }

    public override int Read(byte[] buffer, int offset, int count)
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
}
