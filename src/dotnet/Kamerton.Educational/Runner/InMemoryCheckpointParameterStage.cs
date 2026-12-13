using System;
using System.IO;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.InMemory;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner;

/// <summary>Adapts existing private TensorPack staging to the runner's shared bounded memory store.</summary>
internal sealed class InMemoryCheckpointParameterStage : ITensorPackStagedDestination, IDisposable
{
    private readonly InMemoryStagedArtifactStore store;
    private readonly InMemoryArtifactStage stage;
    private readonly ulong resetPayloadByteCount;
    private bool disposed;

    internal InMemoryCheckpointParameterStage(InMemoryStagedArtifactStore store, ulong resetPayloadByteCount)
    {
        this.store = store;
        this.resetPayloadByteCount = resetPayloadByteCount;
        store.ReserveBytes(resetPayloadByteCount);
        try
        {
            stage = store.CreateStage("parameters.tensorpack");
        }
        catch
        {
            store.ReleaseBytes(resetPayloadByteCount);
            throw;
        }
    }

    public Stream OpenStagingDestination()
    {
        return stage.OpenDestination();
    }

    public Stream OpenStagedSource()
    {
        return stage.OpenSource();
    }

    public void PublishCreateOnce(TensorPackWriteResult result)
    {
        StagedArtifact artifact = stage.Seal();
        if (
            artifact.ByteCount != result.ByteCount
            || !string.Equals(artifact.Sha256, result.Sha256, StringComparison.Ordinal)
        )
        {
            throw new IOException("Private parameter stage differs from the verified TensorPack identity.");
        }

        store.Preflight(artifact);
        store.Publish(artifact);
    }

    public void AbortStaging()
    {
        Dispose();
    }

    public void Dispose()
    {
        if (!disposed)
        {
            disposed = true;
            try
            {
                stage.Dispose();
            }
            finally
            {
                store.ReleaseBytes(resetPayloadByteCount);
            }
        }
    }
}
