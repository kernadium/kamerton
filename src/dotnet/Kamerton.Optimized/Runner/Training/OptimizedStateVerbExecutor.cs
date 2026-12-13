using System;
using System.Numerics;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;

namespace Kamerton.Optimized.Runner.Training;

/// <summary>Typed state-verb operation dispatched over fp32 or bf16 storage.</summary>
internal interface IOptimizedStateVerbOperation
{
    static abstract ConfigurationRecord Admit(EngineRequest request);

    static abstract int Run<TStorage>(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        ref bool started,
        ref string? sourceStateConfigurationSha256
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>;
}

/// <summary>Shared admission, storage-dtype dispatch, and failure boundary for state-verb operations.</summary>
internal static class OptimizedStateVerbExecutor
{
    private enum DiagnosticCapturePolicy
    {
        AllowAdmitted,
        RefuseUnactivated,
    }

    internal static int Execute<TOperation>(OptimizedRunnerDispatchRequest dispatch)
        where TOperation : IOptimizedStateVerbOperation =>
        Execute<TOperation>(dispatch, DiagnosticCapturePolicy.AllowAdmitted);

    internal static int ExecuteWithDiagnosticGuard<TOperation>(OptimizedRunnerDispatchRequest dispatch)
        where TOperation : IOptimizedStateVerbOperation =>
        Execute<TOperation>(dispatch, DiagnosticCapturePolicy.RefuseUnactivated);

    private static int Execute<TOperation>(
        OptimizedRunnerDispatchRequest dispatch,
        DiagnosticCapturePolicy diagnosticPolicy
    )
        where TOperation : IOptimizedStateVerbOperation
    {
        bool started = false;
        string? sourceStateConfigurationSha256 = null;
        try
        {
            ConfigurationRecord configuration = TOperation.Admit(dispatch.Request);
            if (
                diagnosticPolicy == DiagnosticCapturePolicy.RefuseUnactivated
                && OptimizedAdmittedRequestExecution.HasUnactivatedDiagnosticCapture(dispatch.Request)
            )
            {
                return OptimizedAdmittedRequestExecution.PublishNotImplemented(dispatch);
            }

            return configuration.ExecutionConfiguration.StorageDtype == "bf16"
                ? TOperation.Run<BFloat16>(dispatch, configuration, ref started, ref sourceStateConfigurationSha256)
                : TOperation.Run<float>(dispatch, configuration, ref started, ref sourceStateConfigurationSha256);
        }
        catch (Exception error) when (OptimizedTrainingReport.IsStateVerbFailure(error))
        {
            return OptimizedTrainingReport.Failure(dispatch, error, started, sourceStateConfigurationSha256);
        }
    }
}
