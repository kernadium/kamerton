using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.RandomNumberGeneration;

namespace Kamerton.Optimized.Engine;

/// <summary>Typed aggregate input for dotnet_optimized's engine.initialize operation.</summary>
internal sealed record EngineInitializeRequest(
    ConfigurationRecord Configuration,
    AuthenticatedInitializationInput InitializationInput,
    INormalMath NormalMath
);

/// <summary>Typed adapters binding dotnet_optimized engine operations to façade contracts.</summary>
internal static class RegisteredEngineOperations
{
    internal static OptimizedParameterRegistry Initialize(EngineInitializeRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return ParameterInitializer.Initialize(request.Configuration, request.InitializationInput, request.NormalMath);
    }
}
