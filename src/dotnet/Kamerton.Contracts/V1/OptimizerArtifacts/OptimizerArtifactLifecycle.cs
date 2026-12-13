using System;
using System.IO;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Backend-free lifecycle mechanics for one optimizer artifact transaction.</summary>
internal static class OptimizerArtifactLifecycle
{
    internal static PayloadIdentity StageBytes(
        IOptimizerArtifactStageSet stageSet,
        OptimizerArtifactMember member,
        ReadOnlySpan<byte> bytes
    )
    {
        ArgumentNullException.ThrowIfNull(stageSet);
        IOptimizerBoundedByteSink sink = stageSet.BeginExact(member, checked((ulong)bytes.Length));
        using (Stream destination = sink.OpenDestination())
        {
            destination.Write(bytes);
            destination.Flush();
        }

        return stageSet.Seal(member);
    }

    internal static void DisposeSources(OptimizerStateArtifactSources sources, Exception? operationError)
    {
        ArgumentNullException.ThrowIfNull(sources);
        try
        {
            sources.Dispose();
        }
        catch (Exception cleanupError)
        {
            Exception cause = operationError is null
                ? cleanupError
                : new AggregateException(operationError, cleanupError);
            throw new OptimizerException("Optimizer-state load source cleanup failed.", cause);
        }
    }

    internal static void AbortAfterFailure(IOptimizerArtifactStageSet stageSet, Exception operationError)
    {
        ArgumentNullException.ThrowIfNull(stageSet);
        ArgumentNullException.ThrowIfNull(operationError);
        try
        {
            stageSet.Abort();
        }
        catch (Exception abortError)
        {
            throw new OptimizerException(
                "Optimizer artifact staging failed and cleanup was incomplete.",
                new AggregateException(operationError, abortError)
            );
        }
    }

    internal static OptimizerStateArtifactSources CompleteOrDispose(
        IOptimizerArtifactStageSet stageSet,
        OptimizerStateArtifactSources sources
    )
    {
        ArgumentNullException.ThrowIfNull(stageSet);
        ArgumentNullException.ThrowIfNull(sources);
        try
        {
            stageSet.Complete();
            return sources;
        }
        catch (Exception completionError)
        {
            try
            {
                sources.Dispose();
            }
            catch (Exception cleanupError)
            {
                throw new OptimizerException(
                    "Optimizer artifact completion failed and source cleanup was incomplete.",
                    new AggregateException(completionError, cleanupError)
                );
            }

            throw;
        }
    }
}
