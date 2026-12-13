using System;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Runner.TrainStep;
using Kamerton.RunnerSupport.RequestContracts;

namespace Kamerton.Optimized.Runner.ApplyOptimizer;

/// <summary>
/// NAMESPACE-001 retains originating workload only for complete gradient-lineage equality; no batch is
/// consumed.
/// </summary>
internal static class OptimizedApplyOptimizerRequest
{
    internal static ConfigurationRecord Admit(EngineRequest request, Func<MaterializationLimit?>? queryLimit = null)
    {
        ConfigurationRecord configuration = OptimizedTrainStepRequest.AdmitConfiguration(
            request,
            "apply-optimizer",
            queryLimit
        );
        _ = ApplyOptimizerRequestContract.Admit(request);
        return configuration;
    }
}
