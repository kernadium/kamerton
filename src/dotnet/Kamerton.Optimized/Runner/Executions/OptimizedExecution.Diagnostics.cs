using System;
using System.Numerics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Runner.Diagnostic;
using Kamerton.Optimized.Runner.Training;

namespace Kamerton.Optimized.Runner.Executions;

/// <summary>
/// Inactive native diagnostics composition; captures one coherent generation without executing kernels.
/// </summary>
public sealed partial class OptimizedExecution<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal DiagnosticInspectionRequest CaptureDiagnosticInspection(
        AdmittedConfiguration configuration,
        OptimizedExecutionForwardResult<TStorage>? forward = null,
        OptimizedExecutionBackwardResult<TStorage>? backward = null
    )
    {
        ArgumentNullException.ThrowIfNull(configuration);
        lock (operationLock)
        {
            if (
                configuration.ModelConfiguration != ModelConfiguration
                || configuration.ExecutionConfiguration != ExecutionConfiguration
                || configuration.OptimizerConfiguration != OptimizerConfiguration
            )
            {
                throw new DiagnosticException(
                    "Diagnostic configuration must join the actual native model, route and optimizer."
                );
            }
            OptimizedDiagnosticRuntimeSnapshot? runtime = CaptureDiagnosticRuntime(configuration, forward, backward);
            OptimizedTrainingSnapshot<TStorage>? snapshot = training?.Snapshot;
            return snapshot is null
                ? new DiagnosticInspectionRequest(
                    configuration,
                    OptimizedDiagnosticEngineSnapshot.Capture(configuration, CurrentEngine.Parameters, runtime),
                    null
                )
                : OptimizedDiagnosticSnapshotFactory.Capture(configuration, snapshot, runtime);
        }
    }

    private OptimizedDiagnosticRuntimeSnapshot? CaptureDiagnosticRuntime(
        AdmittedConfiguration configuration,
        OptimizedExecutionForwardResult<TStorage>? forward,
        OptimizedExecutionBackwardResult<TStorage>? backward
    )
    {
        if (forward is null)
        {
            return backward is null
                ? null
                : throw new DiagnosticException(
                    "Native gradient evidence requires its matching retained forward cache."
                );
        }
        OptimizedActivationCache<TStorage> cache = forward.ActivationCache
            ?? throw new DiagnosticException("Supplied native runtime evidence requires an actually retained cache.");
        WorkloadConfiguration workload = configuration.WorkloadConfiguration
            ?? throw new DiagnosticException("Native runtime diagnostics require the actual explicit workload.");
        CurrentEngine.RequireInspectionAuthority(cache, workload);
        OptimizedParameterRegistry parameters = CurrentEngine.Parameters;
        return
            forward.BatchIdentity == cache.Scope.BatchIdentity
            && forward.ParameterGenerationId == parameters.ParameterGenerationId
            && (
                backward is null
                || ReferenceEquals(backward.SourceParameters, parameters)
                    && ReferenceEquals(backward.SourceCacheAuthority, cache.InspectionIdentity)
                    && backward.BatchIdentity == forward.BatchIdentity
                    && backward.ParameterGenerationId == parameters.ParameterGenerationId
            )
            ? OptimizedDiagnosticRuntimeSnapshot.Capture(
                cache,
                backward?.GradientRegistry,
                parameters,
                ModelConfiguration,
                workload
            )
            : throw new DiagnosticException(
                "Native runtime evidence must join this exact owner, generation and batch."
            );
    }
}
