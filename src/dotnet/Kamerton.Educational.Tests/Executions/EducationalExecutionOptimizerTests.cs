using System;
using System.Globalization;
using System.Linq;
using System.Reflection;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Snapshot;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Tensor.View;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>Standalone native optimizer application preserves the existing same-core transaction.</summary>
public sealed class EducationalExecutionOptimizerTests
{
    /// <summary>Exercises two independent native compositions, including physically eligible q8 matrices.</summary>
    [Theory]
    [MemberData(
        nameof(ExecutionMatrixData.ExecutionOptimizerCompositionCases),
        MemberType = typeof(ExecutionMatrixData)
    )]
    public void ShouldMatchTrainStepWhenBackwardAndOptimizerAreAppliedSeparately(
        bool bfloat16,
        bool crossEntropy,
        bool hybrid,
        bool outputBias
    )
    {
        // Given: Equal native lineages; hybrid block projections have exactly 4096 elements.
        ModelConfiguration model = hybrid
            ? new ModelConfiguration(2, 64, 64, 1, 2, outputBias, 1.0E-6)
            : Model(outputBias);
        EducationalExecution separate = InitializedTraining(
            model,
            Execution(bfloat16),
            EducationalExecutionTestContext.Optimizer(hybrid)
        );
        EducationalExecution combined = InitializedTraining(
            model,
            Execution(bfloat16),
            EducationalExecutionTestContext.Optimizer(hybrid)
        );
        EducationalExecutionSnapshot retained = separate.Snapshot;
        float[] retainedValues = retained.Parameters["input_projection.weight"].GetReadOnlyStorage<float>().ToArray();

        // When: The non-friend consumer runs forward/backward/apply twice, alongside ordinary TrainStep.
        for (int step = 0; step < 2; step++)
        {
            EducationalExecutionSnapshot actual = EducationalExecutionPublicConsumer.ApplySeparate(
                separate,
                Input(),
                Target(crossEntropy)
            );
            EducationalExecutionSnapshot expected = combined
                .TrainStep(Workload(crossEntropy), Input(), Target(crossEntropy), "combined")
                .Snapshot;

            // Then: Every primary bit and the optimizer-dependent second update agree.
            Assert.Equal(expected.ParameterGenerationId, actual.ParameterGenerationId);
            Assert.Equal(expected.UpdateCount, actual.UpdateCount);
            foreach ((string name, TensorView tensor) in expected.Parameters)
            {
                TensorBitAssertions.Equal(tensor, actual.Parameters[name]);
                Assert.Same(actual.Parameters[name], separate.Snapshot.Parameters[name]);
            }
        }

        Assert.Equal(2UL, separate.Snapshot.UpdateCount);
        Assert.Equal(0UL, retained.UpdateCount);
        Assert.Equal(
            retainedValues,
            retained.Parameters["input_projection.weight"].GetReadOnlyStorage<float>().ToArray()
        );
    }

    /// <summary>
    /// Pure execution preserves gradients, but every adopted generation invalidates them even when parameter bytes are
    /// unchanged.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "active-update")]
    [InlineData(true, Label = "all-frozen-update")]
    public void ShouldRejectRepeatedGradientsWhenOptimizerAdoptsANewRegistry(bool allFrozen)
    {
        // Given: Current gradients and a later valid forward, with prediction between them and optimizer application.
        EducationalExecution native = Training();
        EducationalExecutionSnapshot before = native.Snapshot;
        EducationalExecutionBackwardResult backward = native.Backward(
            Workload(false),
            native.Forward(Workload(false), Input(), "gradient", Target(false), retainActivationCache: true),
            Target(false),
            "gradient"
        );
        float[] gradientValues = backward.Gradients["input_projection.weight"].GetReadOnlyStorage<float>().ToArray();
        EducationalExecutionForwardResult forward = native.Forward(
            Workload(false),
            Input(),
            "retained",
            Target(false),
            retainActivationCache: true
        );
        _ = native.Predict(PredictionWorkload(), Input(), "prediction");

        // When: A successful optimizer apply advances registry ownership, including an all-frozen apply.
        EducationalExecutionSnapshot after = native.ApplyOptimizer(
            backward,
            allFrozen ? Frozen(native.ModelConfiguration) : []
        );

        // Then: Old gradient/cache authority refuses, while retained tensor values remain unchanged.
        Assert.Equal(1UL, after.UpdateCount);
        if (allFrozen)
        {
            Assert.NotEqual(before.ParameterGenerationId, after.ParameterGenerationId);
            Assert.Equal(
                SnapshotParameterIdentity.Create(native.ModelConfiguration, before.Parameters).FingerprintSha256,
                SnapshotParameterIdentity.Create(native.ModelConfiguration, after.Parameters).FingerprintSha256
            );
        }

        Assert.Throws<ArgumentException>(() => native.ApplyOptimizer(backward));
        Assert.Throws<OperatorException>(() => native.Backward(Workload(false), forward, Target(false), "retained"));
        Assert.Equal(
            gradientValues,
            backward.Gradients["input_projection.weight"].GetReadOnlyStorage<float>().ToArray()
        );
    }

    /// <summary>Equal parameter hashes from another instance are not optimizer authority.</summary>
    [Fact]
    public void ShouldPreserveStateAndCacheWhenGradientOwnerIsForeign()
    {
        // Given: Two equal native lineages and an independently retained local forward.
        EducationalExecution native = Training();
        EducationalExecution foreign = Training();
        EducationalExecutionSnapshot before = native.Snapshot;
        EducationalExecutionForwardResult forward = native.Forward(
            Workload(false),
            Input(),
            "local",
            Target(false),
            retainActivationCache: true
        );
        EducationalExecutionBackwardResult backward = foreign.Backward(
            Workload(false),
            foreign.Forward(Workload(false), Input(), "foreign", Target(false), retainActivationCache: true),
            Target(false),
            "foreign"
        );
        Assert.Equal(before.ParameterGenerationId, foreign.Snapshot.ParameterGenerationId);

        // When: A foreign native result is supplied to the local optimizer.
        Assert.Throws<ArgumentException>(() => native.ApplyOptimizer(backward));

        // Then: No state/cache changes occur, and a genuine local backward can still be applied.
        Assert.Equal(0UL, native.Snapshot.UpdateCount);
        Assert.Same(
            before.Parameters["input_projection.weight"],
            native.Snapshot.Parameters["input_projection.weight"]
        );
        Assert.Equal(
            1UL,
            native.ApplyOptimizer(native.Backward(Workload(false), forward, Target(false), "local")).UpdateCount
        );
    }

    /// <summary>
    /// A composed update invalidates earlier gradients and cannot reapply its own already-used gradients.
    /// </summary>
    [Fact]
    public void ShouldRejectStaleGradientsWhenTrainStepHasAlreadyAdopted()
    {
        // Given: A standalone backward result from the current generation.
        EducationalExecution native = Training();
        EducationalExecutionBackwardResult backward = native.Backward(
            Workload(false),
            native.Forward(Workload(false), Input(), "before", Target(false), retainActivationCache: true),
            Target(false),
            "before"
        );

        // When: A full step adopts an all-frozen update with the same primary content identity.
        EducationalExecutionStepResult step = native.TrainStep(
            Workload(false),
            Input(),
            Target(false),
            "step",
            Frozen(native.ModelConfiguration)
        );

        // Then: Neither the older native result nor the step's already-applied result can update again.
        Assert.Throws<ArgumentException>(() => native.ApplyOptimizer(backward));
        Assert.Throws<ArgumentException>(() => native.ApplyOptimizer(step.Backward));
        Assert.Equal(1UL, native.Snapshot.UpdateCount);
    }

    /// <summary>
    /// Finite FP32 optimizer output must not be adopted before BF16 compute materialization succeeds.
    /// </summary>
    [Fact]
    public void ShouldPreserveStateCacheAndGradientWhenComputeMaterializationFails()
    {
        // Given: The existing float.MaxValue bias-update discriminator, plus current gradients and a later cache.
        OptimizerConfiguration optimizer = new(
            OptimizerVariant.AdamW32,
            float.MaxValue,
            0.0,
            0.0,
            1.0E-8,
            0.0,
            new OptimizerVariantPayload()
        );
        EducationalExecution native = InitializedTraining(Model(), Execution(true), optimizer);
        EducationalTrainingState owner = (EducationalTrainingState)
            typeof(EducationalExecution)
                .GetField("training", BindingFlags.Instance | BindingFlags.NonPublic)!
                .GetValue(native)!;
        EducationalTrainingSnapshot before = owner.Snapshot;
        TensorView input = Values([0.0F, 0.0F], 1, 2);
        TensorView target = Values([1.0F, 1.0F], 1, 2);
        EducationalExecutionBackwardResult backward = native.Backward(
            Workload(false),
            native.Forward(Workload(false), input, "gradient", Target(false), retainActivationCache: true),
            target,
            "gradient"
        );
        EducationalExecutionForwardResult retained = native.Forward(
            Workload(false),
            input,
            "retained",
            Target(false),
            retainActivationCache: true
        );

        // When: Applying the exact gradients fails only at the next BF16 compute store.
        Assert.Throws<NonFiniteException>(() => native.ApplyOptimizer(backward));

        // Then: The complete optimizer/model snapshot and cache survive, and the same gradients can be retried frozen.
        Assert.Same(before, owner.Snapshot);
        Assert.NotNull(native.Backward(Workload(false), retained, target, "retained"));
        Assert.Equal(1UL, native.ApplyOptimizer(backward, Frozen(native.ModelConfiguration)).UpdateCount);
    }

    /// <summary>Missing training state and null backward arguments are ordinary native argument failures.</summary>
    [Fact]
    public void ShouldRefuseOptimizerApplicationWhenExecutionHasNoOptimizer()
    {
        // Given: A graph-only native owner with a valid successful backward.
        EducationalExecution graph = InitializedGraph(Model(), Execution(false));
        EducationalExecutionBackwardResult backward = graph.Backward(
            Workload(false),
            graph.Forward(Workload(false), Input(), "graph", Target(false), retainActivationCache: true),
            Target(false),
            "graph"
        );

        // When: Optimizer application is requested without training state or without a result.
        Assert.Throws<InvalidOperationException>(() => graph.ApplyOptimizer(backward));
        Assert.Throws<ArgumentNullException>(() => graph.ApplyOptimizer(null!));

        // Then: The graph remains optimizer-free and its output path remains usable.
        Assert.Null(graph.Snapshot.UpdateCount);
        Assert.NotNull(graph.Predict(PredictionWorkload(), Input(), "after-refusal"));
    }

    private static string[] Frozen(ModelConfiguration model)
    {
        int count = checked((int)OptimizerCohortLayout.Create(ParameterShapePlan.Create(model)).CohortCount);
        return [.. Enumerable.Range(0, count).Select(value => value.ToString(CultureInfo.InvariantCulture))];
    }
}
