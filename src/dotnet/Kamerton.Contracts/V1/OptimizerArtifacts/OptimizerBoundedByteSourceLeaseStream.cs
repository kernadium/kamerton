using System;
using System.IO;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Closes one verification reader and its private-storage lease together.</summary>
internal sealed class OptimizerBoundedByteSourceLeaseStream : Stream
{
    private readonly Action release;
    private readonly Stream reader;
    private readonly IOptimizerBoundedByteSource source;
    private bool disposed;

    internal OptimizerBoundedByteSourceLeaseStream(Stream reader, IOptimizerBoundedByteSource source, Action release)
    {
        this.reader = reader ?? throw new ArgumentNullException(nameof(reader));
        this.source = source ?? throw new ArgumentNullException(nameof(source));
        this.release = release ?? throw new ArgumentNullException(nameof(release));
    }

    public override bool CanRead => !disposed && reader.CanRead;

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
        ObjectDisposedException.ThrowIf(disposed, this);
        return reader.Read(buffer, offset, count);
    }

    public override int Read(Span<byte> buffer)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return reader.Read(buffer);
    }

    public override void Flush()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing && !disposed)
        {
            disposed = true;
            DisposeOwnedReader();
        }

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

    private void DisposeOwnedReader()
    {
        Exception? readerError = null;
        try
        {
            reader.Dispose();
        }
        catch (Exception error)
        {
            readerError = error;
        }

        Exception? sourceError = null;
        try
        {
            (source as IDisposable)?.Dispose();
        }
        catch (Exception error)
        {
            sourceError = error;
        }
        finally
        {
            release();
        }

        ThrowCleanupError(readerError, sourceError);
    }

    private static void ThrowCleanupError(Exception? readerError, Exception? sourceError)
    {
        if (readerError is not null && sourceError is not null)
        {
            throw new IOException(
                "Optimizer TensorPack verification reader and source cleanup both failed.",
                new AggregateException(readerError, sourceError)
            );
        }

        if (readerError is not null || sourceError is not null)
        {
            throw new IOException(
                "Optimizer TensorPack verification source cleanup failed.",
                readerError ?? sourceError
            );
        }
    }
}
