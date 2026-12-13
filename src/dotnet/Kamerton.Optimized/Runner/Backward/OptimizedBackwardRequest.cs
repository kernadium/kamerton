using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.RunnerSupport.RequestContracts;

namespace Kamerton.Optimized.Runner.Backward;

/// <summary>Closed backward admission for either graph inputs or an authenticated retained cache.</summary>
internal static class OptimizedBackwardRequest
{
    internal static ConfigurationRecord Admit(EngineRequest request)
    {
        ConfigurationRecord configuration = OptimizedForwardRequest.AdmitConfiguration(request);
        _ = BackwardRequestContract.Admit(request);
        return configuration;
    }
}
