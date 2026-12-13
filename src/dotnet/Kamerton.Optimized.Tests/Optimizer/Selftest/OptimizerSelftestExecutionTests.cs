using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Runner.Optimizer;
using Kamerton.TestSupport.Selftest;

namespace Kamerton.Optimized.Tests.Optimizer.Selftest;

/// <summary>Runs the optimizer contract on the Optimized engine's own execution paths.</summary>
public sealed class OptimizerSelftestExecutionTests : OptimizerExecutionContractTests
{
    /// <summary>Binds retained cases to native execution and native golden decoding.</summary>
    public OptimizerSelftestExecutionTests()
        : base(
            bfloat16 => bfloat16 ? ExecutionConfigurations.BFloat16Route : ExecutionConfigurations.Float32Route,
            (fixture, route, index) => OptimizerSelftestExecution.Execute(fixture, route, index),
            OptimizerSelftestExecution.ReadGolden,
            OptimizerSelftestSequence.ExecuteSequence
        ) { }
}
