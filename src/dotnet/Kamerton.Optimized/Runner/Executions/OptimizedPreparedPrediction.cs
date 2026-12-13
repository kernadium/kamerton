using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Kernels;

namespace Kamerton.Optimized.Runner.Executions;

/// <summary>Reusable ordinary prediction scratch bound to one execution, graph generation and batch shape.</summary>
/// <remarks>Calls and disposal serialize with the execution. Runtime scheduling may still allocate.</remarks>
public sealed class OptimizedPreparedPrediction<TStorage> : IDisposable
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal OptimizedPreparedPrediction(
        OptimizedExecution<TStorage> owner,
        OptimizedGraphEngine<TStorage> engine,
        WorkloadConfiguration workload,
        OptimizedPredictionWorkspace<TStorage> workspace
    )
    {
        Owner = owner;
        Engine = engine;
        Generation = engine.Parameters.ParameterGenerationId;
        Workload = workload;
        Workspace = workspace;
    }

    internal OptimizedExecution<TStorage> Owner { get; }
    internal OptimizedGraphEngine<TStorage>? Engine { get; private set; }
    internal ParameterGenerationId Generation { get; }
    internal WorkloadConfiguration Workload { get; }
    internal OptimizedPredictionWorkspace<TStorage>? Workspace { get; private set; }

    /// <summary>
    /// Computes every projection and copies the complete output only after successful validation and execution.
    /// </summary>
    /// <param name="input">Immutable contiguous input in the prepared storage dtype and batch/input shape.</param>
    /// <param name="batchIdentity">Already parsed immutable ordinary input identity.</param>
    /// <param name="destination">
    /// Exactly batch size times output width elements; must not overlap input or parameter storage.
    /// </param>
    /// <remarks>On failure the destination is unchanged. Later calls never mutate an earlier caller destination.
    /// Replacement of the bound graph or parameter generation requires a new prepared owner.</remarks>
    public void PredictInto(TensorViewBinding input, BatchIdentity batchIdentity, Span<TStorage> destination)
    {
        Owner.PredictPrepared(this, input, batchIdentity, destination);
    }

    /// <summary>Releases private scratch after any joined call; subsequent use refuses without computation.</summary>
    public void Dispose() => Owner.DisposePrediction(this);

    internal void Close()
    {
        Workspace = null;
        Engine = null;
    }
}
