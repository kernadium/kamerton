using System;
using System.Collections.Generic;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.BFloat16Route;
using Kamerton.Optimized.Tests.Graph;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>Exercises target-free native graph execution, exact existing answers and opaque cache ownership.</summary>
public sealed class OptimizedExecutionGraphTests
{
    /// <summary>Verifies caller-owned dictionary equality cannot redefine exact canonical parameter names.</summary>
    [Fact]
    public void ShouldRejectAliasParameterNamesWhenCallerDictionaryIgnoresCase()
    {
        // Given: Case-insensitive dictionaries with actual canonical names or uppercase aliases.
        ModelConfiguration model = Model();
        Dictionary<string, FloatTensor<float>> canonical = new(Parameters(model), StringComparer.OrdinalIgnoreCase);
        Dictionary<string, FloatTensor<float>> aliases = [with(StringComparer.OrdinalIgnoreCase)];
        foreach (KeyValuePair<string, FloatTensor<float>> parameter in canonical)
        {
            aliases.Add(parameter.Key.ToUpperInvariant(), parameter.Value);
        }

        // When: Both actual key inventories pass through the public native factory.
        Assert.Throws<ArgumentException>(() =>
            OptimizedExecution.CreateGraph<float>(model, Execution<float>(), aliases)
        );
        OptimizedExecution<float> execution = OptimizedExecution.CreateGraph<float>(
            model,
            Execution<float>(),
            canonical
        );

        // Then: The canonical-key positive control is accepted without relabeling any supplied name.
        Assert.Equal(canonical.Keys, execution.Snapshot.Parameters.Keys);
    }

    /// <summary>Verifies public fp32 graph composition retains every independently pinned gradient word.</summary>
    /// <param name="crossEntropy">Whether targets contain class indices.</param>
    /// <param name="outputBias">Whether the output projection has a bias.</param>
    [Theory]
    [InlineData(false, false, Label = "fp32-mse-bias-free")]
    [InlineData(false, true, Label = "fp32-mse-biased")]
    [InlineData(true, false, Label = "fp32-cross-entropy-bias-free")]
    [InlineData(true, true, Label = "fp32-cross-entropy-biased")]
    public void ShouldRetainKnownAnswersWhenNativeFloat32GraphRuns(bool crossEntropy, bool outputBias)
    {
        // Given: The existing two-block independently specified parameters and expected graph answers.
        ModelConfiguration model = Model(outputBias);
        OptimizedExecution<float> execution = OptimizedExecution.CreateGraph<float>(
            model,
            ExecutionConfigurations.Float32Route,
            Parameters(model)
        );
        OptimizedGraphKnownAnswer expected = crossEntropy
            ? outputBias
                ? OptimizedGraphKnownAnswerData.CrossEntropyBiased
                : OptimizedGraphKnownAnswerData.CrossEntropyBiasFree
            : outputBias
                ? OptimizedGraphKnownAnswerData.MeanSquaredErrorBiased
                : OptimizedGraphKnownAnswerData.MeanSquaredErrorBiasFree;

        // When: Public forward accepts no target and backward consumes its exact cache.
        OptimizedExecutionForwardResult<float> forward = execution.Forward(
            Workload(View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2), crossEntropy),
            View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2),
            "native",
            ForwardTarget(View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2), crossEntropy),
            retainActivationCache: true
        );
        OptimizedExecutionBackwardResult<float> backward = execution.Backward(
            Workload(Target<float>(crossEntropy), crossEntropy),
            forward,
            Target<float>(crossEntropy),
            "native"
        );

        // Then: Output, loss, input gradient and every parameter gradient retain their original fp32 words.
        Assert.Equal(expected.Output, forward.Output.Values.ToArray());
        Assert.Equal(expected.Loss, backward.Loss);
        Assert.Equal(expected.InputGradient, backward.InputGradient.Values.ToArray());
        Assert.Equal(expected.Gradients.Length, backward.Gradients.Count);
        foreach (OptimizedGraphExpectedGradient gradient in expected.Gradients)
        {
            Assert.Equal(gradient.Values, backward.Gradients[gradient.Name].Values.ToArray());
        }

        Assert.Equal(execution.Snapshot.ParameterGenerationId, backward.ParameterGenerationId);
        Assert.Equal(forward.ParameterGenerationId, backward.ParameterGenerationId);
        Assert.Equal(BatchIdentity.Parse("native"), forward.BatchIdentity);
        Assert.Null(execution.Snapshot.UpdateCount);
    }

    /// <summary>Verifies the public adapter never widens BF16 output storage or alters pinned stored results.</summary>
    /// <param name="crossEntropy">Whether targets contain class indices.</param>
    /// <param name="outputBias">Whether the output projection has a bias.</param>
    [Theory]
    [InlineData(false, false, Label = "bf16-mse-bias-free")]
    [InlineData(false, true, Label = "bf16-mse-biased")]
    [InlineData(true, false, Label = "bf16-cross-entropy-bias-free")]
    [InlineData(true, true, Label = "bf16-cross-entropy-biased")]
    public void ShouldRetainStoredKnownAnswersWhenNativeBFloat16GraphRuns(bool crossEntropy, bool outputBias)
    {
        // Given: Existing canonical BF16 stored answers and explicitly selected BF16 native execution.
        ModelConfiguration model = Model(outputBias);
        OptimizedExecution<BFloat16> execution = OptimizedExecution.CreateGraph<BFloat16>(
            model,
            ExecutionConfigurations.BFloat16Route,
            Parameters(model)
        );
        BFloat16GraphKnownAnswer expected = BFloat16GraphKnownAnswerData.Get(
            crossEntropy ? LossIdentity.SoftmaxCrossEntropy : LossIdentity.MeanSquaredError,
            outputBias
        );

        // When: Public forward and backward use BF16 views, or exact uint32 class-index targets.
        OptimizedExecutionForwardResult<BFloat16> forward = execution.Forward(
            Workload(View<BFloat16>(OptimizedGraphKnownAnswerData.Input, 2, 2), crossEntropy),
            View<BFloat16>(OptimizedGraphKnownAnswerData.Input, 2, 2),
            "native",
            ForwardTarget(View<BFloat16>(OptimizedGraphKnownAnswerData.Input, 2, 2), crossEntropy),
            retainActivationCache: true
        );
        OptimizedExecutionBackwardResult<BFloat16> backward = execution.Backward(
            Workload(Target<BFloat16>(crossEntropy), crossEntropy),
            forward,
            Target<BFloat16>(crossEntropy),
            "native"
        );

        // Then: Actual output storage remains BF16 while both boundary-matrix gradients remain exact FP32.
        BFloat16GraphTestContext.AssertBits(expected.Output, forward.Output);
        BFloat16GraphTestContext.AssertBits(expected.InputGradient, backward.InputGradient);
        BFloat16GraphTestContext.AssertBits(
            expected.InputWeightGradient,
            backward.Gradients["input_projection.weight"]
        );
        BFloat16GraphTestContext.AssertBits(
            expected.OutputWeightGradient,
            backward.Gradients["output_projection.weight"]
        );
        Assert.Equal(ElementDType.BFloat16, TensorViewBinding.Create(forward.Output).Descriptor.ElementDType);
        Assert.Equal(execution.Snapshot.Parameters.Count, backward.Gradients.Count);
    }

    /// <summary>
    /// Verifies forward authority cannot cross instances or survive a later successful forward/consumption.
    /// </summary>
    [Fact]
    public void ShouldRejectForeignAndConsumedAuthorityWhenNativeBackwardIsRequested()
    {
        // Given: Two native instances with byte-identical parameters and one retained forward.
        ModelConfiguration model = Model();
        OptimizedExecution<float> first = OptimizedExecution.CreateGraph<float>(
            model,
            Execution<float>(),
            Parameters(model)
        );
        OptimizedExecution<float> second = OptimizedExecution.CreateGraph<float>(
            model,
            Execution<float>(),
            Parameters(model)
        );
        TensorViewBinding input = View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        TensorViewBinding target = Target<float>(false);
        OptimizedExecutionForwardResult<float> old = first.Forward(
            Workload(input, false),
            input,
            "batch",
            ForwardTarget(input, false),
            retainActivationCache: true
        );

        // When: Foreign and wrong-batch attempts fail before the rightful cache is replaced and consumed.
        KernelException foreign = Assert.Throws<KernelException>(() =>
            second.Backward(Workload(target, false), old, target, "batch")
        );
        Assert.Throws<KernelException>(() => first.Backward(Workload(target, false), old, target, "wrong"));
        OptimizedExecutionForwardResult<float> current = first.Forward(
            Workload(input, false),
            input,
            "batch",
            ForwardTarget(input, false),
            retainActivationCache: true
        );
        Assert.Throws<KernelException>(() => first.Backward(Workload(target, false), old, target, "batch"));
        _ = first.Backward(Workload(target, false), current, target, "batch");

        // Then: The existing stable stale-cache identity fires, including a second consumption attempt.
        Assert.Equal("stale_or_missing_cache", foreign.Code);
        Assert.Equal(
            "stale_or_missing_cache",
            Assert.Throws<KernelException>(() => first.Backward(Workload(target, false), current, target, "batch")).Code
        );
    }

    /// <summary>Verifies native initialization is deterministic and graph-only execution refuses training.</summary>
    [Fact]
    public void ShouldRetainSeededParametersWhenNativeInitializationIsRepeated()
    {
        // Given: One immutable public configuration and seed.
        ModelConfiguration model = Model();
        OptimizedExecution<float> first = InitializedGraph<float>(model, Execution<float>());

        // When: The same observed strict initialization route runs independently again.
        OptimizedExecution<float> second = InitializedGraph<float>(model, Execution<float>());

        // Then: Both exact generations match and no optimizer state is invented for graph-only execution.
        Assert.Equal(first.Snapshot.ParameterGenerationId, second.Snapshot.ParameterGenerationId);
        Assert.Null(first.OptimizerConfiguration);
        Assert.Throws<InvalidOperationException>(() =>
            first.TrainStep(
                Workload(View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2), false),
                View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2),
                Target<float>(false),
                "batch"
            )
        );
    }

    /// <summary>Verifies native dictionary convenience cannot bypass exact parameter inventory admission.</summary>
    [Fact]
    public void ShouldRejectMalformedParametersWhenNativeGraphIsCreated()
    {
        // Given: Missing, wrong-name and wrong-shape versions of the existing complete registry.
        ModelConfiguration model = Model();
        Dictionary<string, FloatTensor<float>> parameters = Parameters(model);
        _ = parameters.Remove("input_projection.weight");

        // When: Each candidate is supplied through the public factory.
        Assert.Throws<ArgumentException>(() =>
            OptimizedExecution.CreateGraph<float>(model, Execution<float>(), parameters)
        );
        parameters.Add("wrong_parameter", new FloatTensor<float>([1.0F], new TensorShape([1])));
        Assert.Throws<ArgumentException>(() =>
            OptimizedExecution.CreateGraph<float>(model, Execution<float>(), parameters)
        );
        _ = parameters.Remove("wrong_parameter");
        parameters.Add("input_projection.weight", new FloatTensor<float>([1.0F], new TensorShape([1])));

        // Then: Shape mismatch is rejected as well rather than silently rebuilding or omitting parameters.
        Assert.Throws<ArgumentException>(() =>
            OptimizedExecution.CreateGraph<float>(model, Execution<float>(), parameters)
        );
    }
}
