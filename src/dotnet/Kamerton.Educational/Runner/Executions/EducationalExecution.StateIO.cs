using System;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Runner.Training;

namespace Kamerton.Educational.Runner.Executions;

public sealed partial class EducationalExecution
{
    /// <summary>
    /// Dumps a complete training checkpoint through the existing parameter, optimizer and ledger codecs.
    /// </summary>
    /// <returns>
    /// A caller-owned disposable handle retaining private, independently reopenable artifact storage.
    /// </returns>
    public EducationalExecutionCheckpoint DumpState()
    {
        lock (operationLock)
        {
            EducationalTrainingState owner = training
                ?? throw new InvalidOperationException("Graph-only execution has no optimizer state.");
            return owner.DumpCheckpoint();
        }
    }

    /// <summary>Dumps the same complete checkpoint into bounded private memory, without filesystem staging.</summary>
    /// <param name="maximumInMemoryArtifactByteCount"> Positive total serialized-payload budget across the parameter
    /// TensorPack,
    /// optimizer TensorPack, descriptor, generation ledger and last-reset event together, not a separate budget per
    /// member.</param>
    /// <returns>
    /// The same caller-owned, reusable checkpoint handle and authenticated member bytes as filesystem dumping.
    /// </returns>
    /// <remarks> This is not a total-process-memory guarantee: chunk capacity, object overhead, codec working storage
    /// and bounded
    /// metadata copies are additional. Budget refusal preserves all execution state and cache authority.</remarks>
    public EducationalExecutionCheckpoint DumpState(ulong maximumInMemoryArtifactByteCount)
    {
        ArgumentOutOfRangeException.ThrowIfZero(maximumInMemoryArtifactByteCount);
        lock (operationLock)
        {
            EducationalTrainingState owner = training
                ?? throw new InvalidOperationException("Graph-only execution has no optimizer state.");
            return owner.DumpCheckpoint(maximumInMemoryArtifactByteCount);
        }
    }

    /// <summary>Authenticates and restores a complete checkpoint without consuming its handle.</summary>
    /// <param name="checkpoint">
    /// A live checkpoint whose optimizer-state compatibility projection matches this instance.
    /// </param>
    /// <returns>The immutable restored primary snapshot, including its exact saved optimizer update count.</returns>
    /// <remarks>Failure preserves state and cache authority. Success invalidates prior caches and gradients.
    /// Loading retains source initialization/seed and producing configuration; a no-op dump preserves that
    /// provenance.</remarks>
    public EducationalExecutionSnapshot LoadState(EducationalExecutionCheckpoint checkpoint)
    {
        ArgumentNullException.ThrowIfNull(checkpoint);
        lock (operationLock)
        {
            EducationalTrainingState owner = training
                ?? throw new InvalidOperationException("Graph-only execution has no optimizer state.");
            (EducationalExecutionSnapshot result, ComputeParameterRegistry nextCompute) = owner.LoadCheckpoint(
                checkpoint,
                execution,
                computeParameters.Model
            );
            computeParameters = nextCompute;
            latestForward = null;
            return result;
        }
    }
}
