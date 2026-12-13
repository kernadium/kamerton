using System;
using System.Text;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.RunnerSupport.RequestContracts;

namespace Kamerton.Optimized.Runner.Forward;

/// <summary>Closed forward envelope admission, binding dotnet_optimized route rules to shared role checks.</summary>
internal static class OptimizedForwardRequest
{
    internal const string TensorPackContract = ForwardRequestContract.TensorPackContract;
    internal const string TensorPackMediaType = ForwardRequestContract.TensorPackMediaType;

    internal static ConfigurationRecord Admit(EngineRequest request)
    {
        ConfigurationRecord configuration = AdmitConfiguration(request);
        if (request.Verb != "forward")
        {
            throw new ArgumentException("forward requires a workload and the exact configured execution identity.");
        }

        _ = ForwardRequestContract.Admit(request);
        return configuration;
    }

    internal static ConfigurationRecord AdmitConfiguration(EngineRequest request)
    {
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(request.Configuration.GetRawText()));
        ConfigurationRecord configuration = ConfigurationValidator.Validate(
            ConfigurationCodec.Parse(bytes, bytes.Length, ConfigurationCodec.ComputeSha256(bytes))
        );
        return configuration.ExecutionConfiguration == request.RequestedExecution
            ? configuration
            : throw new ArgumentException("Operation requires the exact configured execution identity.");
    }
}
