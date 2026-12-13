using System.Numerics;
using Kamerton.Diagnostics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Training;

namespace Kamerton.Optimized.Runner.Diagnostic;

/// <summary>Production native snapshot composition; performs no graph, loss or optimizer execution.</summary>
internal static class OptimizedDiagnosticSnapshotFactory
{
    internal static DiagnosticInspectionRequest Capture<TStorage>(
        AdmittedConfiguration configuration,
        OptimizedExecution<TStorage> owner,
        OptimizedExecutionForwardResult<TStorage>? forward = null,
        OptimizedExecutionBackwardResult<TStorage>? backward = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return owner.CaptureDiagnosticInspection(configuration, forward, backward);
    }

    internal static DiagnosticInspectionRequest Capture<TStorage>(
        AdmittedConfiguration configuration,
        OptimizedTrainingSnapshot<TStorage> snapshot,
        OptimizedDiagnosticRuntimeSnapshot? runtime = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return new(
            configuration,
            OptimizedDiagnosticEngineSnapshot.Capture(configuration, snapshot, runtime),
            OptimizedDiagnosticOptimizerSnapshot.Capture(configuration, snapshot)
        );
    }
}
