using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.TestSupport.Selftest;

namespace Kamerton.Educational.Tests.Optimizer.Selftest;

/// <summary>Runs the optimizer contract on the Educational engine's own execution paths.</summary>
public sealed partial class OptimizerSelftestExecutionTests : OptimizerExecutionContractTests
{
    /// <summary>Binds retained cases to native execution and native golden decoding.</summary>
    public OptimizerSelftestExecutionTests()
        : base(
            bfloat16 => bfloat16 ? EducationalExecution.BFloat16Route : EducationalExecution.Float32Route,
            (fixture, route, index) => OptimizerSelftestExecution.Execute(fixture, route, index),
            OptimizerSelftestExecution.ReadGolden,
            OptimizerSelftestSequence.ExecuteSequence
        ) { }
}
