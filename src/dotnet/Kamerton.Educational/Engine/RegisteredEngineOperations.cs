using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine.Capability;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.RandomNumberGeneration;

namespace Kamerton.Educational.Engine;

/// <summary>Typed aggregate input for the existing engine.initialize implementation.</summary>
internal sealed record EngineInitializeRequest(
    ModelConfiguration ModelConfiguration,
    AuthenticatedInitializationInput InitializationInput,
    INormalMath NormalMath
);

/// <summary>Typed adapters binding existing engine operations to registry contracts.</summary>
internal static class RegisteredEngineOperations
{
    internal static ParameterRegistry Initialize(EngineInitializeRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return ParameterInitializer.Initialize(
            request.ModelConfiguration,
            request.InitializationInput,
            request.NormalMath
        );
    }

    internal static EducationalCapabilitySnapshot QueryCapabilities(ValidatedExecutionConfiguration request)
    {
        return EducationalCapabilities.QueryCapabilities(request);
    }
}
