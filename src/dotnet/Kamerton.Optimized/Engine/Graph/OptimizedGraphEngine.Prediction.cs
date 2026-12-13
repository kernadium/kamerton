using System;
using System.Numerics;
using System.Runtime.InteropServices;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;

namespace Kamerton.Optimized.Engine.Graph;

/// <content>
/// Prediction without graph records: an owning result, or a prepared workspace and caller-owned output.
/// </content>
internal sealed partial class OptimizedGraphEngine<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    /// <summary>Runs the same typed graph without retaining graph records or replacing backward authority.</summary>
    internal FloatTensor<TStorage> Predict(
        WorkloadConfiguration workload,
        TensorViewBinding input,
        string batchIdentity
    )
    {
        lock (operationLock)
        {
            FloatTensor<TStorage> result = Evaluate(
                workload,
                input,
                batchIdentity,
                retainActivationCache: false
            ).Output;
            return new FloatTensor<TStorage>(result.Values, result.Shape);
        }
    }

    internal OptimizedPredictionWorkspace<TStorage> PreparePrediction(
        WorkloadConfiguration workload,
        int elementwiseMaximumDegree = 0
    )
    {
        lock (operationLock)
        {
            return new(
                configuration.ModelConfiguration,
                workload,
                computeParameters,
                queryPredictionLimit(),
                elementwiseMaximumDegree
            );
        }
    }

    internal void PredictInto(
        WorkloadConfiguration workload,
        TensorViewBinding input,
        BatchIdentity batchIdentity,
        OptimizedPredictionWorkspace<TStorage> workspace,
        Span<TStorage> destination
    )
    {
        ArgumentNullException.ThrowIfNull(batchIdentity);
        lock (operationLock)
        {
            KernelGuard.RequireDestination(destination.Length, workspace.Output.Values.Length, "Prediction");
            ArgumentNullException.ThrowIfNull(input);
            if (input.BindDirect<TStorage>("Graph input").Values.Overlaps(destination))
            {
                throw new ArgumentException(
                    "Prediction destination must not overlap immutable input storage.",
                    nameof(destination)
                );
            }
            foreach (TensorViewBinding parameter in computeParameters.Values)
            {
                if (parameter.BindDirect<TStorage>("Prediction parameter").Values.Overlaps(destination))
                {
                    throw new ArgumentException(
                        "Prediction destination must not overlap immutable parameter storage.",
                        nameof(destination)
                    );
                }
            }
            foreach (ReadOnlyMemory<float> primary in primaryParameterStorage)
            {
                if (MemoryMarshal.AsBytes(primary.Span).Overlaps(MemoryMarshal.AsBytes(destination)))
                {
                    throw new ArgumentException(
                        "Prediction destination must not overlap immutable primary parameter storage.",
                        nameof(destination)
                    );
                }
            }
            FloatTensor<TStorage> result = Evaluate(workload, input, batchIdentity, false, workspace).Output;
            result.Values.CopyTo(destination);
        }
    }
}
