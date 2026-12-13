using System;
using System.IO;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.RunnerSupport.Selftest;

/// <summary>
/// Shared selftest initialization output framing; configuration admission and graph initialization
/// remain in engine-owned callbacks.
/// </summary>
internal static class SelftestInitializationExecution
{
    private static readonly OutputDeclaration InitialParametersOutput = new(
        "initial_parameters",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
        "selftest-initial-parameters.tensorpack"
    );

    internal static byte[] Execute(
        InitializationSelftestInputs fixture,
        ExecutionConfiguration route,
        Func<RetainedSelftestArtifact, ModelConfiguration> parseModel,
        Action<
            ModelConfiguration,
            ExecutionConfiguration,
            AuthenticatedInitializationInput,
            OutputDeclaration,
            Stream
        > initializeGraph,
        Action? numericalStarted = null
    )
    {
        ArgumentNullException.ThrowIfNull(fixture);
        ArgumentNullException.ThrowIfNull(parseModel);
        ModelConfiguration model = parseModel(fixture.Configuration);
        fixture.RequireModel(model);
        return Execute(model, route, fixture.Input, initializeGraph, numericalStarted);
    }

    internal static byte[] Execute(
        ModelConfiguration model,
        ExecutionConfiguration route,
        AuthenticatedInitializationInput input,
        Action<
            ModelConfiguration,
            ExecutionConfiguration,
            AuthenticatedInitializationInput,
            OutputDeclaration,
            Stream
        > initializeGraph,
        Action? numericalStarted = null
    )
    {
        ArgumentNullException.ThrowIfNull(initializeGraph);
        using MemoryStream destination = new();
        numericalStarted?.Invoke();
        initializeGraph(model, route, input, InitialParametersOutput, destination);
        return destination.ToArray();
    }
}
