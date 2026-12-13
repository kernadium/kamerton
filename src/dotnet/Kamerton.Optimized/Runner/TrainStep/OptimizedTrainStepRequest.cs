using System;
using System.Text;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.RunnerSupport.RequestContracts;

namespace Kamerton.Optimized.Runner.TrainStep;

/// <summary>Closed train-step envelope with authenticated state lineage and held optional diagnostics.</summary>
internal static class OptimizedTrainStepRequest
{
    internal static ConfigurationRecord Admit(EngineRequest request, Func<MaterializationLimit?>? queryLimit = null)
    {
        ConfigurationRecord configuration = AdmitConfiguration(request, "train-step", queryLimit);
        _ = TrainStepRequestContract.Admit(request);
        return configuration;
    }

    internal static ConfigurationRecord AdmitConfiguration(
        EngineRequest request,
        string verb,
        Func<MaterializationLimit?>? queryLimit = null
    )
    {
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(request.Configuration.GetRawText()));
        ConfigurationRecord configuration = ConfigurationValidator.Validate(
            ConfigurationCodec.Parse(bytes, bytes.Length, ConfigurationCodec.ComputeSha256(bytes))
        );
        if (
            !(
                request.Verb == verb
                && configuration.OptimizerConfiguration is not null
                && configuration.WorkloadConfiguration?.LossIdentity is not null
                && configuration.ExecutionConfiguration == request.RequestedExecution
            )
        )
        {
            throw new ArgumentException(
                "Training requires an optimizer, a loss workload, and the exact configured execution identity."
            );
        }

        Initialization.MaterializationAdmission.RequireTraining(configuration, queryLimit);
        return configuration;
    }
}
