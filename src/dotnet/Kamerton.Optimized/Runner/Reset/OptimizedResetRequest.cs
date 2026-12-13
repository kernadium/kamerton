using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.RunnerSupport.RequestContracts;

namespace Kamerton.Optimized.Runner.Reset;

/// <summary>Closed ordinary reset action over initial or authenticated producer-bound state.</summary>
internal static class OptimizedResetRequest
{
    internal static ConfigurationRecord Admit(EngineRequest request)
    {
        ConfigurationRecord configuration = OptimizedForwardRequest.AdmitConfiguration(request);
        _ = ResetRequestContract.Admit(request);
        return configuration;
    }
}
