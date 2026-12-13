using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Kernels;

namespace Kamerton.Optimized.Runner.Executions;

/// <content>Ordinary prepared inference with independent scratch and serialized graph-generation custody.</content>
public sealed partial class OptimizedExecution<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    /// <summary>Prepares reusable prediction storage without publishing an output or backward authority.</summary>
    /// <param name="workload">Fixed positive batch size and null loss identity.</param>
    /// <returns>An exclusively owned prediction workspace, not a borrowed output tensor.</returns>
    public OptimizedPreparedPrediction<TStorage> PreparePrediction(WorkloadConfiguration workload) =>
        PreparePrediction(workload, elementwiseMaximumDegree: 0);

    internal OptimizedPreparedPrediction<TStorage> PreparePrediction(
        WorkloadConfiguration workload,
        int elementwiseMaximumDegree
    )
    {
        RequireForwardTarget(workload, null);
        lock (operationLock)
        {
            OptimizedGraphEngine<TStorage> engine = CurrentEngine;
            return new(this, engine, workload, engine.PreparePrediction(workload, elementwiseMaximumDegree));
        }
    }

    internal void PredictPrepared(
        OptimizedPreparedPrediction<TStorage> prepared,
        TensorViewBinding input,
        BatchIdentity batchIdentity,
        Span<TStorage> destination
    )
    {
        lock (operationLock)
        {
            RequirePredictionOwner(prepared);
            CurrentEngine.PredictInto(prepared.Workload, input, batchIdentity, prepared.Workspace!, destination);
        }
    }

    internal void DisposePrediction(OptimizedPreparedPrediction<TStorage> prepared)
    {
        lock (operationLock)
        {
            if (!ReferenceEquals(prepared.Owner, this))
            {
                throw new InvalidOperationException("Prepared prediction belongs to a different execution.");
            }
            prepared.Close();
        }
    }

    private void RequirePredictionOwner(OptimizedPreparedPrediction<TStorage> prepared)
    {
        ObjectDisposedException.ThrowIf(prepared.Workspace is null, prepared);
        OptimizedGraphEngine<TStorage> engine = CurrentEngine;
        if (
            !ReferenceEquals(prepared.Owner, this)
            || !ReferenceEquals(prepared.Engine, engine)
            || prepared.Generation != engine.Parameters.ParameterGenerationId
        )
        {
            throw new InvalidOperationException(
                "Prepared prediction no longer matches its execution and parameter generation."
            );
        }
    }
}
