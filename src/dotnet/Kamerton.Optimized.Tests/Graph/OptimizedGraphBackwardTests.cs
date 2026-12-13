using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Xunit;
using static Kamerton.Optimized.Tests.Graph.OptimizedGraphTestContext;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;
using OptimizedGraphBackwardResult = Kamerton.Optimized.Engine.Graph.OptimizedGraphBackwardResult<float>;
using OptimizedGraphEngine = Kamerton.Optimized.Engine.Graph.OptimizedGraphEngine<float>;
using OptimizedGraphForwardResult = Kamerton.Optimized.Engine.Graph.OptimizedGraphForwardResult<float>;

namespace Kamerton.Optimized.Tests.Graph;

/// <summary>Verifies dotnet_optimized loss selection and complete reverse composition.</summary>
public sealed class OptimizedGraphBackwardTests
{
    private static readonly float[] ExpectedInputGradient = [0.041015625F, 0.0546875F];
    private static readonly float[] ExpectedInputWeightGradient = [0.123046875F, 0.1640625F, 0.1640625F, 0.21875F];
    private static readonly float[] ExpectedOutputWeightGradient = [0.5625F, 0.75F, 0.75F, 1.0F];
    private static readonly float[] ExpectedFinalScaleGradient = [0.5625F, 1.0F];
    private static readonly float[] ExpectedOutputBiasGradient = [1.25F, 0.5F];

    /// <summary>Verifies all MSE gradients match the zero-residual-branch fixture.</summary>
    [Fact]
    public void ShouldProduceCompleteExpectedGradientsWhenMseBackwardRuns()
    {
        // Given: One matching forward cache and an all-zero regression target.
        ConfigurationRecord configuration = CreateConfiguration(rmsEpsilon: 3.5);
        OptimizedGraphEngine engine = CreateGraphEngine(configuration);
        OptimizedGraphForwardResult forward = engine.Forward(
            configuration.WorkloadConfiguration!,
            ContiguousView([3, 4], [1, 2]),
            "batch_0001"
        );

        // When: Backward evaluates MSE and reverses the complete graph.
        OptimizedGraphBackwardResult result = engine.Backward(
            configuration.WorkloadConfiguration!,
            forward.ActivationCache,
            ContiguousView([0, 0], [1, 2]),
            "batch_0001"
        );

        // Then: Loss, input gradient, ordered registry, and selected gradients are exact.
        Assert.Equal(0.78125F, result.Loss.Values[0]);
        Assert.Equal(ExpectedInputGradient, result.InputGradient.Values.ToArray());
        Assert.Equal(7, result.Gradients.Count);
        Assert.Equal(engine.Parameters.ParameterGenerationId, result.Gradients.SourceParameterGenerationId);
        Assert.Equal(ExpectedInputWeightGradient, result.Gradients.Get("input_projection.weight").Values.ToArray());
        Assert.Equal(ExpectedOutputWeightGradient, result.Gradients.Get("output_projection.weight").Values.ToArray());
        Assert.Equal(
            ExpectedFinalScaleGradient,
            result.Gradients.Get("final_normalization.normalization_scale").Values.ToArray()
        );
        Assert.All(result.Gradients.Get("blocks.00000000.down_projection.weight").Values.ToArray(), value =>
            Assert.Equal(0.0F, value)
        );
        Assert.Equal("mean_squared_error_forward", result.Receipt.KernelOperations[0]);
        Assert.Equal("mean_squared_error_backward", result.Receipt.KernelOperations[1]);
    }

    /// <summary>Verifies the affine output branch publishes its exact bias gradient.</summary>
    [Fact]
    public void ShouldProduceBiasGradientWhenBiasedOutputBackwardRuns()
    {
        // Given: A biased MSE graph whose output is [1.25,0.5].
        ConfigurationRecord configuration = CreateConfiguration(outputBias: true, rmsEpsilon: 3.5);
        OptimizedGraphEngine engine = CreateGraphEngine(configuration);
        OptimizedGraphForwardResult forward = engine.Forward(
            configuration.WorkloadConfiguration!,
            ContiguousView([3, 4], [1, 2]),
            "batch_0001"
        );

        // When: Backward evaluates the all-zero target.
        OptimizedGraphBackwardResult result = engine.Backward(
            configuration.WorkloadConfiguration!,
            forward.ActivationCache,
            ContiguousView([0, 0], [1, 2]),
            "batch_0001"
        );

        // Then: Dense backward contributes one complete bias gradient and canonical entry.
        Assert.Equal(ExpectedOutputBiasGradient, result.Gradients.Get("output_projection.bias").Values.ToArray());
        Assert.Equal(8, result.Gradients.Count);
        Assert.Contains("dense_backward", result.Receipt.KernelOperations);
    }

    /// <summary>Verifies uint32 class targets select stable softmax cross entropy.</summary>
    [Fact]
    public void ShouldEvaluateStableCrossEntropyWhenClassTargetIsSelected()
    {
        // Given: Two finite logits and class one as an exact uint32 target.
        ConfigurationRecord configuration = CreateConfiguration(LossIdentity.SoftmaxCrossEntropy, rmsEpsilon: 3.5);
        OptimizedGraphEngine engine = CreateGraphEngine(configuration);
        OptimizedGraphForwardResult forward = engine.Forward(
            configuration.WorkloadConfiguration!,
            ContiguousView([3, 4], [1, 2]),
            "batch_0001"
        );

        // When: Backward evaluates the selected classification loss.
        OptimizedGraphBackwardResult result = engine.Backward(
            configuration.WorkloadConfiguration!,
            forward.ActivationCache,
            ContiguousClassIndex([1], [1]),
            "batch_0001"
        );

        // Then: Stable max-shift loss matches independent binary64 ln(1 + exp(-0.25)) within <= 2 ULP.
        float expected = (float)Math.Log(1.0 + Math.Exp(-0.25));
        int ulpDistance = Math.Abs(
            BitConverter.SingleToInt32Bits(result.Loss.Values[0]) - BitConverter.SingleToInt32Bits(expected)
        );
        Assert.InRange(ulpDistance, 0, 2);
        Assert.Equal(7, result.Gradients.Count);
        Assert.Equal("softmax_cross_entropy_forward", result.Receipt.KernelOperations[0]);
        Assert.Equal("softmax_cross_entropy_backward", result.Receipt.KernelOperations[1]);
    }
}
