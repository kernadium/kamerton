using System;
using System.IO;
using System.Numerics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.RunnerSupport.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Optimized.Runner.Initialization;

/// <summary>Executes the common initialization KAT through this engine's ordinary graph initialization path.</summary>
internal static class InitializationSelftestExecution
{
    internal static byte[] Execute(
        InitializationSelftestInputs fixture,
        ExecutionConfiguration route,
        Action? numericalStarted = null
    )
    {
        return SelftestInitializationExecution.Execute(
            fixture,
            route,
            static artifact =>
            {
                ConfigurationCandidate source = ConfigurationCodec.Parse(
                    artifact.CopyBytes(),
                    checked((int)artifact.ByteCount),
                    artifact.Identity.Sha256
                );
                _ = ConfigurationValidator.ValidateInitializationSource(source);
                return source.ModelConfiguration;
            },
            InitializeByRoute,
            numericalStarted
        );
    }

    internal static byte[] Execute(
        ModelConfiguration model,
        ExecutionConfiguration route,
        AuthenticatedInitializationInput input,
        Action? numericalStarted = null
    )
    {
        return SelftestInitializationExecution.Execute(model, route, input, InitializeByRoute, numericalStarted);
    }

    private static void InitializeByRoute(
        ModelConfiguration model,
        ExecutionConfiguration route,
        AuthenticatedInitializationInput input,
        OutputDeclaration output,
        Stream destination
    )
    {
        if (route.ComputeDtype == "fp32")
        {
            _ = OptimizedExecution.InitializeGraph<float>(model, route, input, output, destination);
        }
        else if (route.ComputeDtype == "bf16")
        {
            _ = OptimizedExecution.InitializeGraph<BFloat16>(model, route, input, output, destination);
        }
        else
        {
            throw new ArgumentException("The selftest initialization route requires an admitted fp32 or bf16 dtype.");
        }
    }
}
