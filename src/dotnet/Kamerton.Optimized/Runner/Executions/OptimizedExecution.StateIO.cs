using System;
using System.Numerics;
using Kamerton.Optimized.Runner.Training;

namespace Kamerton.Optimized.Runner.Executions;

public sealed partial class OptimizedExecution<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    /// <summary>Captures complete training state in privately owned, reopenable existing checkpoint members.</summary>
    /// <remarks>
    /// The caller disposes the handle after closing its read streams. Dumping preserves backward authority.
    /// </remarks>
    public OptimizedExecutionCheckpoint DumpState()
    {
        lock (operationLock)
        {
            OptimizedTrainingState<TStorage> owner = training
                ?? throw new InvalidOperationException("Graph-only execution has no optimizer state.");
            return owner.DumpCheckpoint();
        }
    }

    /// <summary>Restores complete saved state under this owner's compatible optimizer-state projection.</summary>
    /// <remarks>Loading borrows the handle and retains source initialization/seed and producing configuration.
    /// Failure preserves state and cache; success invalidates old backward authority. A no-op dump preserves source
    /// provenance.</remarks>
    public OptimizedExecutionSnapshot LoadState(OptimizedExecutionCheckpoint checkpoint)
    {
        ArgumentNullException.ThrowIfNull(checkpoint);
        lock (operationLock)
        {
            OptimizedTrainingState<TStorage> owner = training
                ?? throw new InvalidOperationException("Graph-only execution has no optimizer state.");
            return owner.LoadCheckpoint(checkpoint);
        }
    }
}
