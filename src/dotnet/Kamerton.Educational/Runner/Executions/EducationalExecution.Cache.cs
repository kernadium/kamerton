using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Optimizer;

namespace Kamerton.Educational.Runner.Executions;

public sealed partial class EducationalExecution
{
    /// <summary>
    /// Retains one private forward for ordinary backward, without a redundant scalar loss evaluation.
    /// </summary>
    internal EducationalExecutionForwardResult ForwardForBackward(
        WorkloadConfiguration workload,
        TensorView input,
        TensorView target,
        string batchIdentity
    )
    {
        RequireForwardTarget(workload, target);
        Loss.RequireTarget(ModelConfiguration, workload, target);
        lock (operationLock)
        {
            GraphForwardResult result = GraphForward.Execute(
                ModelConfiguration,
                workload,
                computeParameters,
                input,
                batchIdentity,
                execution
            );
            EducationalExecutionForwardResult forward = new(
                cacheOwner,
                result.Output,
                result.ActivationCache,
                null,
                training is null ? null : OptimizerPhaseIdentity.CaptureSource("input", input)
            );
            latestForward?.ActivationCache?.Invalidate();
            latestForward = forward;
            return forward;
        }
    }

    /// <summary>Adopts an already authenticated private native cache, without recomputing forward.</summary>
    /// <remarks>The process adapter must authenticate the complete producer-report snapshot join first.</remarks>
    internal EducationalExecutionForwardResult RestoreActivationCache(
        WorkloadConfiguration workload,
        ActivationCache cache
    )
    {
        ArgumentNullException.ThrowIfNull(workload);
        ArgumentNullException.ThrowIfNull(cache);
        lock (operationLock)
        {
            ParameterRegistry parameters = training?.Snapshot.Parameters ?? graphParameters!;
            cache.RequireStructure(ModelConfiguration, workload);
            cache.RequireLiveGeneration(parameters.ParameterGenerationId);
            if (cache.Profile != execution.Profile)
            {
                throw new ArgumentException("The restored cache belongs to another execution profile.");
            }

            EducationalExecutionForwardResult restored = new(cacheOwner, cache.Output, cache, null);
            parameters.RegisterActivationCache(cache);
            latestForward?.ActivationCache?.Invalidate();
            latestForward = restored;
            return restored;
        }
    }
}
