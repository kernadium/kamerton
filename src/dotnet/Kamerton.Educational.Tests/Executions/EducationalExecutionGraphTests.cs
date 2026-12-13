using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Tests.Tensor.View;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>Checks public graph composition against the exact existing educational operators.</summary>
public sealed class EducationalExecutionGraphTests
{
    /// <summary>
    /// Compares original tensor bits for both loss and storage routes, with model width unlike output width.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-mse")]
    [InlineData(false, true, Label = "fp32-cross-entropy")]
    [InlineData(true, false, Label = "bf16-mse")]
    [InlineData(true, true, Label = "bf16-cross-entropy")]
    public void ShouldMatchTheExistingGraphWhenNativeForwardAndBackwardExecute(bool bfloat16, bool crossEntropy)
    {
        // Given: A native graph and a separate cache owner over identical immutable primary tensors.
        EducationalExecution native = InitializedGraph(Model(), Execution(bfloat16));
        ParameterRegistry parameters = Parameters(native.Snapshot);
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            native.ModelConfiguration,
            parameters,
            Profile(bfloat16),
            new Model(native.ModelConfiguration, Profile(bfloat16).Profile)
        );
        TensorView input = Input();
        TensorView target = Target(crossEntropy);

        // When: Native and direct-core execution each run one target-free forward and matching backward.
        EducationalExecutionForwardResult actualForward = native.Forward(
            Workload(crossEntropy),
            input,
            "native-graph",
            Target(crossEntropy),
            retainActivationCache: true
        );
        GraphForwardResult expectedForward = GraphForward.Execute(
            native.ModelConfiguration,
            Workload(crossEntropy),
            compute,
            input,
            "native-graph",
            Profile(bfloat16)
        );
        EducationalExecutionBackwardResult actual = native.Backward(
            Workload(crossEntropy),
            actualForward,
            target,
            "native-graph"
        );
        GraphBackwardResult expected = GraphBackward.Execute(
            native.ModelConfiguration,
            Workload(crossEntropy),
            parameters,
            compute,
            expectedForward.ActivationCache,
            target,
            "native-graph",
            Profile(bfloat16)
        );

        // Then: The native route preserves every prediction, loss and gradient bit without result-buffer copies.
        TensorBitAssertions.Equal(expectedForward.Output, actualForward.Output);
        Assert.Same(actualForward.ActivationCache!.Output, actualForward.Output);
        Assert.Equal(
            BitConverter.SingleToUInt32Bits(expected.Loss.GetReadOnlyStorage<float>()[0]),
            BitConverter.SingleToUInt32Bits(actual.Loss)
        );
        TensorBitAssertions.Equal(expected.InputGradient, actual.InputGradient);
        Assert.Equal(expected.GradientRegistry.Count, actual.Gradients.Count);
        foreach (GradientRegistryEntry gradient in expected.GradientRegistry)
        {
            TensorBitAssertions.Equal(gradient.Tensor, actual.Gradients[gradient.Name.CanonicalName]);
        }

        Assert.Throws<NotSupportedException>(() => ((IDictionary<string, TensorView>)actual.Gradients).Clear());
        Assert.Null(native.Snapshot.UpdateCount);
        Assert.Throws<InvalidOperationException>(() =>
            native.TrainStep(Workload(crossEntropy), input, target, "no-optimizer")
        );
    }

    /// <summary>
    /// The internal ordinary-backward precursor retains graph authority without evaluating scalar loss twice.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-deferred-loss")]
    [InlineData(true, Label = "bf16-deferred-loss")]
    public void ShouldDeferLossEvaluationWhenPrivateForwardPreparesOrdinaryBackward(bool bfloat16)
    {
        // Given: A finite source target whose squared error will overflow only when loss is numerically evaluated.
        EducationalExecution native = InitializedGraph(Model(), Execution(bfloat16));
        TensorView overflow = Values([1.0E20F, 1.0E20F], 1, 2);

        // When: The internal precursor validates the target and executes only the native graph forward.
        EducationalExecutionForwardResult forward = native.ForwardForBackward(
            Workload(false),
            Input(),
            overflow,
            "private-backward"
        );

        // Then: No redundant loss was evaluated; the later backward reaches that error once and consumes its private
        // cache.
        Assert.Null(forward.Loss);
        Assert.NotNull(forward.ActivationCache);
        Assert.Same(forward.Output, forward.ActivationCache.Output);
        Assert.Throws<NonFiniteException>(() =>
            native.Backward(Workload(false), forward, overflow, "private-backward")
        );
        OperatorException stale = Assert.Throws<OperatorException>(() =>
            native.Backward(Workload(false), forward, overflow, "private-backward")
        );
        Assert.Equal(OperatorException.StaleOrMissingCache, stale.Code);
    }

    /// <summary>
    /// Distinguishes owner identity even when parameters, batch identity and configuration are equal.
    /// </summary>
    [Fact]
    public void ShouldRejectForeignAndSupersededCachesWhenNativeOwnersShareParameterValues()
    {
        // Given: Identically initialized independent owners, each retaining a same-batch forward result.
        EducationalExecution first = InitializedGraph(Model(), Execution(false));
        EducationalExecution second = InitializedGraph(Model(), Execution(false));
        EducationalExecutionForwardResult firstForward = first.Forward(
            Workload(false),
            Input(),
            "same-batch",
            Target(false),
            retainActivationCache: true
        );
        EducationalExecutionForwardResult secondForward = second.Forward(
            Workload(false),
            Input(),
            "same-batch",
            Target(false),
            retainActivationCache: true
        );

        // When: The second owner receives foreign authority, and the first publishes a newer forward.
        OperatorException foreign = Assert.Throws<OperatorException>(() =>
            second.Backward(Workload(false), firstForward, Target(false), "same-batch")
        );
        EducationalExecutionForwardResult latest = first.Forward(
            Workload(false),
            Input(),
            "latest",
            Target(false),
            retainActivationCache: true
        );
        OperatorException stale = Assert.Throws<OperatorException>(() =>
            first.Backward(Workload(false), firstForward, Target(false), "same-batch")
        );

        // Then: Neither refusal consumes the proper latest cache, and its successful backward is one-use.
        Assert.Equal(OperatorException.StaleOrMissingCache, foreign.Code);
        Assert.Equal(OperatorException.StaleOrMissingCache, stale.Code);
        Assert.NotNull(second.Backward(Workload(false), secondForward, Target(false), "same-batch"));
        Assert.NotNull(first.Backward(Workload(false), latest, Target(false), "latest"));
        Assert.Throws<OperatorException>(() => first.Backward(Workload(false), latest, Target(false), "latest"));
    }

    /// <summary>
    /// Documents the existing core boundary: wrong-batch admission precedes consumption, numeric failure follows it.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-loss-overflow")]
    [InlineData(true, Label = "bf16-loss-overflow")]
    public void ShouldConsumeBackwardAuthorityWhenAdmittedLossEvaluationFails(bool bfloat16)
    {
        // Given: Finite source targets whose squared error overflows only after cache consumption.
        EducationalExecution native = InitializedGraph(Model(), Execution(bfloat16));
        EducationalExecutionForwardResult forward = native.Forward(
            Workload(false),
            Input(),
            "attempt",
            Target(false),
            retainActivationCache: true
        );
        TensorView overflow = Values([1.0E20F, 1.0E20F], 1, 2);

        // When: A wrong batch is refused, then a numerically failing matching backward is attempted.
        Assert.Throws<OperatorException>(() => native.Backward(Workload(false), forward, Target(false), "wrong"));
        Assert.Throws<NonFiniteException>(() => native.Backward(Workload(false), forward, overflow, "attempt"));

        // Then: Retry requires a fresh forward, while prior read-only output values remain usable.
        Assert.Throws<OperatorException>(() => native.Backward(Workload(false), forward, Target(false), "attempt"));
        Assert.Equal(new TensorShape([1, 2]), forward.Output.Shape);
        Assert.NotNull(
            native.Backward(
                Workload(false),
                native.Forward(Workload(false), Input(), "retry", Target(false), retainActivationCache: true),
                Target(false),
                "retry"
            )
        );
    }
}
