using System.IO;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>
/// Ordinary native initialization and optional forward outputs enforce their public boundary contracts.
/// </summary>
public sealed class OptimizedExecutionInitializationBoundaryTests
{
    /// <summary>Loss computation and activation-cache retention are independent explicit choices.</summary>
    [Theory]
    [InlineData(false, false, Label = "prediction-only")]
    [InlineData(false, true, Label = "target-free-cache")]
    [InlineData(true, false, Label = "loss-without-cache")]
    [InlineData(true, true, Label = "loss-and-cache")]
    public void ShouldReturnOnlyRequestedOptionalValuesWhenForwardChoicesVary(bool loss, bool cache)
    {
        // Given: One graph-only owner with separately specified workload and cache-retention choices.
        OptimizedExecution<float> execution = InitializedGraph<float>(Model(), Execution<float>());
        WorkloadConfiguration workload = loss ? Workload(Input()) : new WorkloadConfiguration(2, null);

        // When: Forward receives a target exactly when scalar loss was requested.
        OptimizedExecutionForwardResult<float> result = execution.Forward(
            workload,
            Input(),
            "optional",
            loss ? Target<float>(false) : null,
            cache
        );

        // Then: Neither optional value is invented, and the prediction is independent of both choices.
        Assert.Equal(loss, result.Loss.HasValue);
        Assert.Equal(cache, result.HasActivationCache);
        Assert.Equal(
            execution.Predict(new WorkloadConfiguration(2, null), Input(), "prediction").Values.ToArray(),
            result.Output.Values.ToArray()
        );
        if (loss && cache)
        {
            Assert.Equal(result.Loss, execution.Backward(workload, result, Target<float>(false), "optional").Loss);
        }
    }

    private static TensorViewBinding Input()
    {
        return View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
    }
}

/// <summary>The optimized engine's ordinary initialization behind the shared output-boundary tests.</summary>
public sealed class OptimizedInitializationBoundarySuite : InitializationBoundarySuite
{
    internal override OutputDeclaration ParameterOutput =>
        TensorPackOutput("initial_parameters", "parameters.tensorpack");

    internal override OutputDeclaration StateOutput =>
        TensorPackOutput("initial_optimizer_state_tensorpack", "state.tensorpack");

    internal override InitializationRecord InitializeTraining(
        OutputDeclaration parameterOutput,
        Stream parameterDestination,
        OutputDeclaration stateOutput,
        Stream stateDestination
    )
    {
        return OptimizedExecution
            .InitializeTraining<float>(
                Model(),
                Execution<float>(),
                OptimizerFacadeTestContext.Optimizer(),
                InitializationInput(),
                parameterOutput,
                parameterDestination,
                stateOutput,
                stateDestination
            )
            .InitializationRecord!;
    }

    private static OutputDeclaration TensorPackOutput(string name, string path)
    {
        return new(name, "kamerton:tensorpack:1.0", "application/vnd.kamerton.tensorpack.v1", path);
    }
}
