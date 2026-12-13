using System;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Runner.Initialization;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.RunnerSupport.Selftest;

namespace Kamerton.Optimized.Runner.Selftest;

/// <summary>The dotnet_optimized executions and route admission that the shared selftest run calls.</summary>
internal static class OptimizedSelftestExecution
{
    internal static SelftestEngineBindings Engine { get; } =
        new(
            route =>
            {
                if (!ExecutionConfigurations.Contains(route))
                {
                    throw new ArgumentException("Selftest requires a registered dotnet_optimized route.");
                }
            },
            new SelftestCommonCalls(
                ScalarSelftestExecution.Execute,
                PrngSelftestExecution.ExecutePermutation,
                PrngSelftestExecution.ExecuteNormal,
                InitializationSelftestExecution.Execute
            ),
            new SelftestNumericalCalls(
                GraphSelftestExecution.Execute,
                OptimizerSelftestExecution.Execute,
                OptimizerSelftestExecution.ReadGolden
            )
        );
}
