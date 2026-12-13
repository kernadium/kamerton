using System;
using System.IO;

namespace Kamerton.TensorPack;

/// <summary>Retains one verified TensorPack privately until the runner's whole-output transaction.</summary>
internal sealed class RunnerTensorPackStage : ITensorPackStagedDestination, IDisposable
{
    private readonly DirectoryInfo directory = Directory.CreateTempSubdirectory("kamerton-init-");
    private readonly string path;
    private bool sealedStage;
    private bool disposed;

    internal RunnerTensorPackStage()
    {
        path = Path.Combine(directory.FullName, "parameters.tensorpack");
    }

    public Stream OpenStagingDestination()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None);
    }

    public Stream OpenStagedSource()
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        return new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
    }

    public void PublishCreateOnce(TensorPackWriteResult result)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        if (sealedStage)
        {
            throw new InvalidOperationException("Private parameter stage is already sealed.");
        }

        using Stream source = OpenStagedSource();
        string digest = TensorPackStreamHasher.Hash(source, result.ByteCount);
        if (!string.Equals(digest, result.Sha256, StringComparison.Ordinal))
        {
            throw new IOException("Private parameter stage changed after verification.");
        }

        // Publication here is only to the composing runner; no requested output path exists yet.
        sealedStage = true;
    }

    public void AbortStaging()
    {
        Dispose();
    }

    public void Dispose()
    {
        if (!disposed)
        {
            File.Delete(path);
            directory.Delete();
            disposed = true;
        }
    }
}
