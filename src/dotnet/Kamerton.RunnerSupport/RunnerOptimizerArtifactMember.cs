using System;
using System.IO;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Contracts.V1.Streams;

namespace Kamerton.RunnerSupport;

/// <summary>One exact private regular-file member behind optimizer-owned byte ports.</summary>
internal sealed class RunnerOptimizerArtifactMember : IOptimizerBoundedByteSink, IDisposable
{
    private const int TransferBufferByteCount = 64 * 1024;
    private bool destinationOpened;
    private bool disposed;
    private bool writeCompleted;

    internal RunnerOptimizerArtifactMember(string path, ulong byteCount)
    {
        StagedPath = Path.GetFullPath(path);
        ByteCount = byteCount;
    }

    public ulong ByteCount { get; }

    internal bool IsSealed { get; private set; }

    internal string StagedPath { get; }

    public Stream OpenDestination()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (destinationOpened)
        {
            throw new InvalidOperationException("Optimizer artifact destination was already opened.");
        }

        FileStream destination = new(
            StagedPath,
            new FileStreamOptions
            {
                Access = FileAccess.Write,
                BufferSize = TransferBufferByteCount,
                Mode = FileMode.CreateNew,
                Options = FileOptions.SequentialScan,
                Share = FileShare.None,
            }
        );
        destinationOpened = true;
        return new RunnerOptimizerExactWriteStream(destination, ByteCount, MarkWriteCompleted);
    }

    internal Stream OpenVerificationSource()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (!writeCompleted)
        {
            throw new InvalidOperationException("Optimizer artifact member has not been completely written.");
        }

        FileInfo file = new(StagedPath);
        _ =
            file.Exists && file.LinkTarget is null && checked((ulong)file.Length) == ByteCount
                ? file
                : throw new IOException("Optimizer artifact stage is absent or changed before reopening.");

        return new FileStream(
            StagedPath,
            new FileStreamOptions
            {
                Access = FileAccess.Read,
                BufferSize = TransferBufferByteCount,
                Mode = FileMode.Open,
                Options = FileOptions.SequentialScan,
                Share = FileShare.Read,
            }
        );
    }

    internal PayloadIdentity Seal()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (!writeCompleted || IsSealed)
        {
            throw new InvalidOperationException("Optimizer artifact member is not ready for sealing.");
        }

        using Stream source = OpenVerificationSource();
        string sha256 = ArtifactPath.HashExactBytes(source, ByteCount, "optimizer_artifact_stage");
        IsSealed = true;
        return new PayloadIdentity(ByteCount, sha256);
    }

    public void Dispose()
    {
        if (disposed)
        {
            return;
        }

        FileSystemArtifactBytes.RemoveFailedStage(StagedPath);
        disposed = true;
    }

    private void MarkWriteCompleted()
    {
        writeCompleted = true;
    }
}

/// <summary>Nonseekable exact-length wrapper that flushes private bytes before reopening.</summary>
internal sealed class RunnerOptimizerExactWriteStream : BoundedWriteOnlyStream
{
    private readonly Action complete;
    private readonly FileStream destination;

    internal RunnerOptimizerExactWriteStream(FileStream destination, ulong expectedByteCount, Action complete)
        : base(expectedByteCount)
    {
        this.destination = destination;
        this.complete = complete;
    }

    public override void Flush()
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
        destination.Flush(flushToDisk: true);
    }

    protected override void WriteRange(ulong byteOffset, ReadOnlySpan<byte> buffer)
    {
        destination.Write(buffer);
    }

    protected override IOException CreateOverflowException()
    {
        return new IOException("Optimizer artifact member exceeds its exact staged extent.");
    }

    protected override void OnUnderwrite()
    {
        DisposeUnderwrittenDestination();
    }

    protected override void OnCompleted()
    {
        FlushAndDisposeDestination();
        complete();
    }

    private void DisposeUnderwrittenDestination()
    {
        try
        {
            destination.Dispose();
        }
        catch (Exception cleanupError)
        {
            throw new IOException(
                "Underwritten optimizer artifact storage could not be closed.",
                new AggregateException(UnderwriteError(), cleanupError)
            );
        }

        throw UnderwriteError();
    }

    private void FlushAndDisposeDestination()
    {
        Exception? flushError = null;
        try
        {
            destination.Flush(flushToDisk: true);
        }
        catch (Exception error)
        {
            flushError = error;
        }

        try
        {
            destination.Dispose();
        }
        catch (Exception disposeError)
        {
            Exception cause = flushError is null ? disposeError : new AggregateException(flushError, disposeError);
            throw new IOException("Optimizer artifact storage could not be durably closed.", cause);
        }

        if (flushError is not null)
        {
            throw new IOException("Optimizer artifact storage could not be durably flushed.", flushError);
        }
    }

    private static IOException UnderwriteError()
    {
        return new IOException("Optimizer artifact member ended before its exact staged extent.");
    }
}
