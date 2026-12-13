using System;
using System.IO;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.OptimizerSupport.State;

/// <summary>Adapts the optimizer-owned exact state member to TensorPack private staging.</summary>
internal sealed class OptimizerTensorPackStageDestination : ITensorPackStagedDestination
{
    private readonly ulong exactByteCount;
    private readonly IOptimizerArtifactStageSet stageSet;
    private PayloadIdentity? sealedIdentity;
    private IOptimizerBoundedByteSink? sink;
    private IOptimizerBoundedByteSource? verificationSource;

    internal OptimizerTensorPackStageDestination(IOptimizerArtifactStageSet stageSet, ulong exactByteCount)
    {
        this.stageSet = stageSet ?? throw new ArgumentNullException(nameof(stageSet));
        this.exactByteCount = exactByteCount;
    }

    public Stream OpenStagingDestination()
    {
        if (sink is not null)
        {
            throw new InvalidOperationException("Optimizer-state TensorPack stage was already opened.");
        }

        sink = stageSet.BeginExact(OptimizerArtifactMember.StateTensorPack, exactByteCount);
        return sink.OpenDestination();
    }

    public Stream OpenStagedSource()
    {
        _ = sink ?? throw new InvalidOperationException("Optimizer-state TensorPack stage has not been written.");
        if (sealedIdentity is not null || verificationSource is not null)
        {
            throw new InvalidOperationException("Optimizer-state TensorPack verification source was already opened.");
        }

        sealedIdentity = stageSet.Seal(OptimizerArtifactMember.StateTensorPack);
        verificationSource = stageSet.Reopen(OptimizerArtifactMember.StateTensorPack);
        try
        {
            Stream reader = verificationSource.OpenSource();
            return new OptimizerBoundedByteSourceLeaseStream(reader, verificationSource, ReleaseVerificationSource);
        }
        catch (Exception operationError)
        {
            DisposeVerificationSource(operationError);
            throw;
        }
    }

    public void PublishCreateOnce(TensorPackWriteResult result)
    {
        throw new NotSupportedException("Optimizer persistence composes TensorPack with its three-member stage set.");
    }

    public void AbortStaging()
    {
        Exception? cleanupError = null;
        try
        {
            DisposeVerificationSource(operationError: null);
        }
        catch (Exception error)
        {
            cleanupError = error;
        }

        try
        {
            stageSet.Abort();
        }
        catch (Exception abortError)
        {
            throw cleanupError is null
                ? abortError
                : new IOException(
                    "Optimizer TensorPack verification and stage cleanup both failed.",
                    new AggregateException(cleanupError, abortError)
                );
        }

        if (cleanupError is not null)
        {
            throw cleanupError;
        }
    }

    internal PayloadIdentity RequireSealedIdentity()
    {
        return sealedIdentity
            ?? throw new InvalidOperationException("Optimizer-state TensorPack stage has not been sealed.");
    }

    private void DisposeVerificationSource(Exception? operationError)
    {
        IOptimizerBoundedByteSource? source = verificationSource;
        verificationSource = null;
        if (source is not IDisposable disposable)
        {
            return;
        }

        try
        {
            disposable.Dispose();
        }
        catch (Exception cleanupError)
        {
            throw operationError is null
                ? cleanupError
                : new IOException(
                    "Optimizer TensorPack verification source cleanup failed.",
                    new AggregateException(operationError, cleanupError)
                );
        }
    }

    private void ReleaseVerificationSource()
    {
        verificationSource = null;
    }
}
