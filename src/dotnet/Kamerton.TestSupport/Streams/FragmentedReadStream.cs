using System;
using System.IO;

namespace Kamerton.TestSupport.Streams;

/// <summary>
/// A nonseekable stream that fragments every read and records how much was asked for and read; optionally it fails
/// every read after the first.
/// </summary>
internal sealed class FragmentedReadStream(byte[] content, int fragmentByteCount, bool failAfterFirstRead = false)
    : Stream
{
    private int position;
    private int readCount;

    internal int MaximumRequestedByteCount { get; private set; }

    internal int TotalReadByteCount => position;

    public override bool CanRead => true;

    public override bool CanSeek => false;

    public override bool CanWrite => false;

    public override long Length => throw new NotSupportedException();

    public override long Position
    {
        get => throw new NotSupportedException();
        set => throw new NotSupportedException();
    }

    public override int Read(byte[] buffer, int offset, int count)
    {
        if (failAfterFirstRead && readCount++ > 0)
        {
            throw new IOException("Injected source failure.");
        }

        MaximumRequestedByteCount = Math.Max(MaximumRequestedByteCount, count);
        int available = content.Length - position;
        int copied = Math.Min(Math.Min(count, fragmentByteCount), available);
        content.AsSpan(position, copied).CopyTo(buffer.AsSpan(offset, copied));
        position += copied;
        return copied;
    }

    public override void Flush() { }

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
