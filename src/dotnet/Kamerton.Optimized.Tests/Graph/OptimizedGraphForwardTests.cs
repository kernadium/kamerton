using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Xunit;
using static Kamerton.Optimized.Tests.Graph.OptimizedGraphTestContext;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;
using OptimizedGraphEngine = Kamerton.Optimized.Engine.Graph.OptimizedGraphEngine<float>;
using OptimizedGraphForwardResult = Kamerton.Optimized.Engine.Graph.OptimizedGraphForwardResult<float>;

namespace Kamerton.Optimized.Tests.Graph;

/// <summary>Verifies dotnet_optimized composes the complete GRAPH-001 forward path.</summary>
public sealed class OptimizedGraphForwardTests
{
    private static readonly float[] ExpectedBiasFreeOutput = [0.75F, 1.0F];
    private static readonly float[] ExpectedBiasedOutput = [1.25F, 0.5F];

    /// <summary>Verifies one residual block and both normalizations execute in graph order.</summary>
    [Fact]
    public void ShouldProduceExpectedOutputWhenBiasFreeGraphRuns()
    {
        // Given: Identity boundary projections, a zero residual branch, and exact RMS arithmetic.
        ConfigurationRecord configuration = CreateConfiguration(rmsEpsilon: 3.5);
        OptimizedGraphEngine engine = CreateGraphEngine(configuration);

        // When: The optimized graph executes one complete forward operation.
        OptimizedGraphForwardResult result = engine.Forward(
            configuration.WorkloadConfiguration!,
            ContiguousView([3, 4], [1, 2]),
            "batch_0001"
        );

        // Then: The residual is unchanged and the final RMSNorm produces the expected output.
        Assert.Equal(ExpectedBiasFreeOutput, result.Output.Values.ToArray());
        Assert.Equal("engine.forward", result.Receipt.OperationId);
        Assert.Equal(engine.Parameters.ParameterGenerationId, result.Receipt.Scope.ParameterGenerationId);
        Assert.Equal(9, result.Receipt.KernelOperations.Count);
        Assert.Equal("matrix_multiplication", result.Receipt.KernelOperations[0]);
        Assert.Equal("matrix_multiplication", result.Receipt.KernelOperations[^1]);
        Assert.Equal("residual_forward", result.Receipt.KernelOperations[6]);
        Assert.Same(result.Output, result.ActivationCache.Output);
    }

    /// <summary>Verifies the configured output bias selects the dense head exactly once.</summary>
    [Fact]
    public void ShouldUseDenseOutputHeadWhenOutputBiasIsEnabled()
    {
        // Given: The same graph with the closed output-bias branch enabled.
        ConfigurationRecord configuration = CreateConfiguration(outputBias: true, rmsEpsilon: 3.5);

        // When: Forward applies the registered positive and negative bias values.
        OptimizedGraphForwardResult result = CreateGraphEngine(configuration)
            .Forward(configuration.WorkloadConfiguration!, ContiguousView([3, 4], [1, 2]), "batch_0001");

        // Then: Only the output head changes and its leaf route is dense_forward.
        Assert.Equal(ExpectedBiasedOutput, result.Output.Values.ToArray());
        Assert.Equal("dense_forward", result.Receipt.KernelOperations[^1]);
        Assert.NotNull(result.ActivationCache.FinalActivation.DenseOutput);
    }

    /// <summary>Verifies graph output identity is independent of the later selected loss.</summary>
    [Fact]
    public void ShouldPreserveForwardOutputWhenCrossEntropyIsSelected()
    {
        // Given: A graph selecting softmax cross entropy instead of mean-squared error.
        ConfigurationRecord configuration = CreateConfiguration(LossIdentity.SoftmaxCrossEntropy, rmsEpsilon: 3.5);

        // When: Forward stops at logits, before loss evaluation.
        OptimizedGraphForwardResult result = CreateGraphEngine(configuration)
            .Forward(configuration.WorkloadConfiguration!, ContiguousView([3, 4], [1, 2]), "batch_0001");

        // Then: The output remains the same graph logits and contains no loss operation.
        Assert.Equal(ExpectedBiasFreeOutput, result.Output.Values.ToArray());
        Assert.DoesNotContain("softmax_cross_entropy_forward", result.Receipt.KernelOperations);
    }
}
