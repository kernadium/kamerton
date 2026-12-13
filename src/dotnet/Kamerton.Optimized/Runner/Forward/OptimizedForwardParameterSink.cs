using System;
using System.IO;
using Kamerton.Optimized.Engine.State;
using Kamerton.SnapshotArtifacts.EngineState;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Runner.Forward;

/// <summary>
/// Defers model-inventory refusal until the existing bounded TensorPack reader authenticates every byte.
/// </summary>
internal sealed class OptimizedForwardParameterSink(EngineStateStagedRecordSink inner) : ITensorPackStagedRecordSink
{
    private EngineStateException? semanticFailure;

    public Stream OpenRecord(TensorPackRecordDescriptor descriptor)
    {
        if (semanticFailure is not null)
        {
            return Stream.Null;
        }

        try
        {
            return inner.OpenRecord(descriptor);
        }
        catch (EngineStateException error)
        {
            semanticFailure = error;
            return Stream.Null;
        }
    }

    public void Commit()
    {
        // The codec calls Commit only after complete length, container, CRC and SHA authentication.
        try
        {
            if (semanticFailure is not null)
            {
                throw semanticFailure;
            }

            inner.Commit();
        }
        catch (EngineStateException error)
        {
            throw new ArgumentException(
                "Authenticated forward parameters do not match the configured inventory.",
                error
            );
        }
    }

    public void Abort()
    {
        inner.Abort();
    }
}
