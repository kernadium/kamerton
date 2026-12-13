using System;
using System.Collections.Generic;
using System.IO;
using System.Threading;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.RunnerSupport;

/// <summary>Reference-counted private storage retained only by completed member sources.</summary>
internal sealed class RunnerOptimizerArtifactStorage
{
    private const int TransferBufferByteCount = 64 * 1024;
    private readonly List<RunnerOptimizerArtifactMember> members = [];
    private readonly Lock sync = new();
    private bool cleanupComplete;
    private bool completed;
    private bool invalidated;
    private int leaseCount = 1;

    internal RunnerOptimizerArtifactStorage()
    {
        DirectoryPath = Path.Combine(Path.GetTempPath(), $"kamerton-optimizer-stage-{Guid.NewGuid():N}");
        Directory.CreateDirectory(DirectoryPath);
    }

    internal string DirectoryPath { get; }

    internal void Register(RunnerOptimizerArtifactMember member)
    {
        ArgumentNullException.ThrowIfNull(member);
        lock (sync)
        {
            if (completed || invalidated)
            {
                throw new InvalidOperationException("Optimizer artifact storage cannot register another member.");
            }

            members.Add(member);
        }
    }

    internal void Acquire()
    {
        lock (sync)
        {
            if (invalidated)
            {
                throw new InvalidOperationException("Optimizer artifact storage is no longer available.");
            }

            leaseCount = checked(leaseCount + 1);
        }
    }

    internal void CompleteOwner()
    {
        lock (sync)
        {
            if (completed || invalidated)
            {
                throw new InvalidOperationException("Optimizer artifact storage cannot complete twice.");
            }

            completed = true;
            ReleaseLease();
        }
    }

    internal void Abort()
    {
        lock (sync)
        {
            if (completed)
            {
                throw new InvalidOperationException("Completed optimizer artifact storage cannot be aborted.");
            }

            invalidated = true;
            leaseCount = 0;
            Cleanup();
        }
    }

    internal void Release()
    {
        lock (sync)
        {
            ReleaseLease();
        }
    }

    internal void RequireAvailable()
    {
        lock (sync)
        {
            if (invalidated)
            {
                throw new InvalidOperationException("Optimizer artifact source storage is closed.");
            }
        }
    }

    private void ReleaseLease()
    {
        if (leaseCount > 0)
        {
            leaseCount--;
        }

        if (leaseCount == 0)
        {
            invalidated = true;
            Cleanup();
        }
    }

    private void Cleanup()
    {
        if (cleanupComplete)
        {
            return;
        }

        List<Exception> errors = [];
        foreach (RunnerOptimizerArtifactMember member in members)
        {
            try
            {
                member.Dispose();
            }
            catch (Exception error)
            {
                errors.Add(error);
            }
        }

        TryRemoveDirectory(errors);
        if (errors.Count != 0)
        {
            throw new IOException("Optimizer artifact storage cleanup failed.", new AggregateException(errors));
        }

        cleanupComplete = true;
    }

    private void TryRemoveDirectory(List<Exception> errors)
    {
        try
        {
            Directory.Delete(DirectoryPath, recursive: false);
        }
        catch (DirectoryNotFoundException) { }
        catch (Exception error)
        {
            errors.Add(error);
        }
    }

    internal static FileStream OpenReadable(string path, ulong byteCount)
    {
        FileInfo file = new(path);
        _ =
            file.Exists && file.LinkTarget is null && checked((ulong)file.Length) == byteCount
                ? file
                : throw new IOException("Optimizer artifact stage is absent or changed before reopening.");
        return new FileStream(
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
    }
}

/// <summary>One independently reopenable lease over a completed private member.</summary>
internal sealed class RunnerOptimizerArtifactSource : IOptimizerOwnedBoundedByteSource
{
    private readonly string path;
    private readonly RunnerOptimizerArtifactStorage storage;
    private bool disposed;

    internal RunnerOptimizerArtifactSource(RunnerOptimizerArtifactStorage storage, string path, ulong byteCount)
    {
        this.storage = storage ?? throw new ArgumentNullException(nameof(storage));
        this.path = Path.GetFullPath(path);
        ByteCount = byteCount;
        storage.Acquire();
    }

    public ulong ByteCount { get; }

    public Stream OpenSource()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        storage.RequireAvailable();
        return RunnerOptimizerArtifactStorage.OpenReadable(path, ByteCount);
    }

    public void Dispose()
    {
        if (disposed)
        {
            return;
        }

        storage.Release();
        disposed = true;
    }
}
