using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Initialization;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.RunnerSupport.Selftest;

namespace Kamerton.Educational.Runner.Selftest;

/// <summary>The dotnet_educational executions and route admission that the shared selftest run calls.</summary>
internal static class EducationalSelftestExecution
{
    internal static SelftestEngineBindings Engine { get; } =
        new(
            route =>
            {
                _ = ExecutionConfigurationMapper.FromProtocol(route);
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
