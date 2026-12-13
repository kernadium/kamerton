using System;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Runner.Executions;
using Kamerton.RunnerSupport.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Educational.Runner.Initialization;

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
            static source =>
                ConfigurationCodec
                    .ParseAndValidate(source.CopyBytes(), checked((int)source.ByteCount), source.Identity.Sha256)
                    .ModelConfiguration,
            static (model, executionRoute, input, output, destination) =>
                _ = EducationalExecution.InitializeGraph(model, executionRoute, input, output, destination),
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
        return SelftestInitializationExecution.Execute(
            model,
            route,
            input,
            static (modelConfiguration, executionRoute, initializationInput, output, destination) =>
                _ = EducationalExecution.InitializeGraph(
                    modelConfiguration,
                    executionRoute,
                    initializationInput,
                    output,
                    destination
                ),
            numericalStarted
        );
    }
}
