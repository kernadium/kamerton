using System.Linq;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using Xunit;
using static Kamerton.Optimized.Tests.Graph.OptimizedGraphKnownAnswerData;
using static Kamerton.Optimized.Tests.Graph.OptimizedGraphTestContext;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;
using OptimizedGraphBackwardResult = Kamerton.Optimized.Engine.Graph.OptimizedGraphBackwardResult<float>;
using OptimizedGraphEngine = Kamerton.Optimized.Engine.Graph.OptimizedGraphEngine<float>;
using OptimizedGraphForwardResult = Kamerton.Optimized.Engine.Graph.OptimizedGraphForwardResult<float>;

namespace Kamerton.Optimized.Tests.Graph;

/// <summary>Verifies pinned two-row, two-block results across every loss/bias branch.</summary>
public sealed class OptimizedGraphKnownAnswerTests
{
    /// <summary>Verifies the bias-free MSE graph against its complete exact-bit KAT.</summary>
    [Fact]
    public void ShouldMatchKnownAnswerWhenMseBiasFreeGraphRuns()
    {
        // Given: The independent bias-free MSE graph fixture and complete expected result.
        // When: The two-row, two-block graph executes forward and backward.
        // Then: Every graph output and gradient matches the exact-bit known answer.
        AssertKnownAnswer(MeanSquaredErrorBiasFree);
    }

    /// <summary>Verifies the biased MSE graph against its complete exact-bit KAT.</summary>
    [Fact]
    public void ShouldMatchKnownAnswerWhenMseBiasedGraphRuns()
    {
        // Given: The independent biased MSE graph fixture and complete expected result.
        // When: The two-row, two-block graph executes forward and backward.
        // Then: Every graph output and gradient matches the exact-bit known answer.
        AssertKnownAnswer(MeanSquaredErrorBiased);
    }

    /// <summary>Verifies the bias-free CE graph against its complete exact-bit KAT.</summary>
    [Fact]
    public void ShouldMatchKnownAnswerWhenCrossEntropyBiasFreeGraphRuns()
    {
        // Given: The independent bias-free cross-entropy fixture and complete expected result.
        // When: The two-row, two-block graph executes forward and backward.
        // Then: Every graph output and gradient matches the exact-bit known answer.
        AssertKnownAnswer(CrossEntropyBiasFree);
    }

    /// <summary>Verifies the biased CE graph against its complete exact-bit KAT.</summary>
    [Fact]
    public void ShouldMatchKnownAnswerWhenCrossEntropyBiasedGraphRuns()
    {
        // Given: The independent biased cross-entropy fixture and complete expected result.
        // When: The two-row, two-block graph executes forward and backward.
        // Then: Every graph output and gradient matches the exact-bit known answer.
        AssertKnownAnswer(CrossEntropyBiased);
    }

    private static void AssertKnownAnswer(OptimizedGraphKnownAnswer knownAnswer)
    {
        ConfigurationRecord configuration = CreateConfiguration(
            knownAnswer.LossIdentity,
            knownAnswer.OutputBias,
            batchSize: 2,
            rmsEpsilon: 0.25,
            blockCount: 2,
            intermediateWidth: 2
        );
        OptimizedGraphEngine engine = CreateGraphEngine(configuration, ParameterValues);
        OptimizedGraphForwardResult forward = engine.Forward(
            configuration.WorkloadConfiguration!,
            ContiguousView(Input, [2, 2]),
            "kat_batch_0001"
        );
        TensorViewBinding target =
            knownAnswer.LossIdentity == LossIdentity.MeanSquaredError
                ? ContiguousView(MeanSquaredErrorTarget, [2, 2])
                : ContiguousClassIndex(ClassIndexTarget, [2]);
        OptimizedGraphBackwardResult backward = engine.Backward(
            configuration.WorkloadConfiguration!,
            forward.ActivationCache,
            target,
            "kat_batch_0001"
        );

        Assert.Equal(knownAnswer.Output, forward.Output.Values.ToArray());
        Assert.Equal(knownAnswer.Loss, backward.Loss.Values[0]);
        Assert.Equal(knownAnswer.InputGradient, backward.InputGradient.Values.ToArray());
        Assert.Equal(knownAnswer.Gradients.Length, backward.Gradients.Count);
        Assert.Equal(
            knownAnswer.Gradients.Select(expected => expected.Name),
            backward.Gradients.Select(actual => actual.Name.CanonicalName)
        );
        foreach (OptimizedGraphExpectedGradient expected in knownAnswer.Gradients)
        {
            Assert.Equal(expected.Values, backward.Gradients.Get(expected.Name).Values.ToArray());
        }
    }
}
