using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Tests.Tensor.View;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>Prediction shares the existing graph math without retaining or registering backward records.</summary>
public sealed class EducationalPredictionTests
{
    /// <summary>Pins exact output parity across dtype, loss selection, and biased/bias-free output heads.</summary>
    [Theory]
    [MemberData(nameof(ExecutionMatrixData.PredictionParityCases), MemberType = typeof(ExecutionMatrixData))]
    public void ShouldPreserveEveryOutputBitWhenOnlyPredictionIsRequested(
        bool bfloat16,
        bool crossEntropy,
        bool outputBias
    )
    {
        // Given: The ordinary two-block graph, including model width distinct from output width.
        EducationalExecution native = InitializedGraph(Model(outputBias), Execution(bfloat16));
        TensorView input = Input();

        // When: Prediction-only and cache-producing forward use the same immutable input and parameters.
        TensorView prediction = native.Predict(PredictionWorkload(), input, "prediction-only");
        EducationalExecutionForwardResult forward = native.Forward(
            Workload(crossEntropy),
            input,
            "cached-forward",
            Target(crossEntropy),
            retainActivationCache: true
        );

        // Then: Prediction returns only the original typed output; the unchanged forward retains a usable full cache.
        TensorBitAssertions.Equal(forward.Output, prediction);
        Assert.Equal(bfloat16 ? ElementDType.BFloat16 : ElementDType.Binary32, prediction.ElementDType);
        Assert.Equal(native.ModelConfiguration.BlockCount, forward.ActivationCache!.Blocks.Count);
        Assert.NotNull(forward.ActivationCache!.FinalNormalization);
        Assert.NotNull(native.Backward(Workload(crossEntropy), forward, Target(crossEntropy), "cached-forward"));
    }

    /// <summary>
    /// A closed existing cache registry rejects every registration, distinguishing prediction from forward.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-no-registration")]
    [InlineData(true, Label = "bf16-no-registration")]
    public void ShouldProduceWithoutCacheRegistrationWhenTheGenerationCacheRegistryIsClosed(bool bfloat16)
    {
        // Given: Immutable parameters whose cache registry is permanently closed after one ordinary forward.
        EducationalExecution native = InitializedGraph(Model(), Execution(bfloat16));
        ParameterRegistry parameters = Parameters(native.Snapshot);
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            Model(),
            parameters,
            Profile(bfloat16),
            new Model(Model(), Profile(bfloat16).Profile)
        );
        GraphForwardResult before = GraphForward.Execute(
            Model(),
            Workload(false),
            compute,
            Input(),
            "before-close",
            Profile(bfloat16)
        );
        parameters.InvalidateActivationCaches();

        // When: Prediction executes despite closed backward authority, but cache-producing forward attempts
        // registration.
        TensorView prediction = GraphForward.Predict(
            Model(),
            PredictionWorkload(),
            compute,
            Input(),
            "prediction-only",
            Profile(bfloat16)
        );
        OperatorException registration = Assert.Throws<OperatorException>(() =>
            GraphForward.Execute(Model(), Workload(false), compute, Input(), "registration-control", Profile(bfloat16))
        );

        // Then: Exact prediction succeeds without registering any cache; the ordinary registration control fails.
        TensorBitAssertions.Equal(before.Output, prediction);
        Assert.Equal(OperatorException.StaleOrMissingCache, registration.Code);
        Assert.Contains("before cache publication", registration.Message, StringComparison.Ordinal);
    }

    /// <summary>
    /// Prediction is not another cache-producing forward and does not retire a caller's existing authority.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-retained-authority")]
    [InlineData(true, Label = "bf16-retained-authority")]
    public void ShouldPreserveBackwardAuthorityAndStateWhenPredictionRunsBetweenForwardAndBackward(bool bfloat16)
    {
        // Given: A training owner with an existing public cache and immutable primary snapshot.
        EducationalExecution native = Training(bfloat16);
        EducationalExecutionSnapshot before = native.Snapshot;
        EducationalExecutionForwardResult retained = native.Forward(
            Workload(false),
            Input(),
            "retained",
            Target(false),
            retainActivationCache: true
        );

        // When: A prediction-only call runs before the matching backward.
        TensorView prediction = native.Predict(PredictionWorkload(), Input(), "unretained-prediction");
        EducationalExecutionBackwardResult backward = native.Backward(
            Workload(false),
            retained,
            Target(false),
            "retained"
        );

        // Then: Prediction is identical, no optimizer generation changes, and the original cache is consumed only once.
        TensorBitAssertions.Equal(retained.Output, prediction);
        Assert.True(float.IsFinite(backward.Loss));
        Assert.Equal(before.ParameterGenerationId, native.Snapshot.ParameterGenerationId);
        Assert.Equal(before.UpdateCount, native.Snapshot.UpdateCount);
        Assert.Same(
            before.Parameters["input_projection.weight"],
            native.Snapshot.Parameters["input_projection.weight"]
        );
        Assert.Throws<OperatorException>(() => native.Backward(Workload(false), retained, Target(false), "retained"));
    }

    /// <summary>
    /// Prediction keeps the same source validation and cannot discard a valid cache on a failed input.
    /// </summary>
    [Fact]
    public void ShouldPreservePriorAuthorityWhenPredictionInputIsInvalid()
    {
        // Given: A graph owner and a cache-producing forward with valid input.
        EducationalExecution native = InitializedGraph(Model(), Execution(false));
        EducationalExecutionForwardResult retained = native.Forward(
            Workload(false),
            Input(),
            "retained",
            Target(false),
            retainActivationCache: true
        );

        // When: Prediction receives a tensor with the wrong configured input shape.
        OperatorException error = Assert.Throws<OperatorException>(() =>
            native.Predict(PredictionWorkload(), Values([1.0F], 1, 1), "invalid-prediction")
        );

        // Then: The same stable shape error is exposed publicly and earlier backward authority is intact.
        Assert.Equal(OperatorException.DimensionMismatch, error.Code);
        Assert.NotNull(native.Backward(Workload(false), retained, Target(false), "retained"));
    }
}
