using System;
using System.Numerics;
using System.Reflection;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Graph;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>
/// Standalone native optimizer application refuses foreign, stale or unsupported requests without mutation.
/// </summary>
public sealed class OptimizedExecutionOptimizerFailureTests
{
    /// <summary>Content equality is insufficient to transfer optimizer authority between native instances.</summary>
    [Fact]
    public void ShouldPreserveStateAndCacheWhenGradientOwnerIsForeign()
    {
        // Given: Equal native lineages and a retained forward owned by the local instance.
        OptimizedExecution<float> native = Training<float>();
        OptimizedExecution<float> foreign = Training<float>();
        TensorViewBinding input = View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        OptimizedExecutionSnapshot before = native.Snapshot;
        OptimizedExecutionForwardResult<float> forward = native.Forward(
            Workload(input, false),
            input,
            "local",
            ForwardTarget(input, false),
            retainActivationCache: true
        );
        OptimizedExecutionBackwardResult<float> backward = foreign.Backward(
            Workload(Target<float>(false), false),
            foreign.Forward(
                Workload(input, false),
                input,
                "foreign",
                ForwardTarget(input, false),
                retainActivationCache: true
            ),
            Target<float>(false),
            "foreign"
        );
        Assert.Equal(before.ParameterGenerationId, foreign.Snapshot.ParameterGenerationId);

        // When: Gradients from the other owner are offered to the local optimizer.
        Assert.Throws<ArgumentException>(() => native.ApplyOptimizer(backward));

        // Then: The current state/cache survive and local gradients remain applicable.
        Assert.Equal(0UL, native.Snapshot.UpdateCount);
        Assert.Same(
            before.Parameters["input_projection.weight"],
            native.Snapshot.Parameters["input_projection.weight"]
        );
        Assert.Equal(
            1UL,
            native
                .ApplyOptimizer(
                    native.Backward(Workload(Target<float>(false), false), forward, Target<float>(false), "local")
                )
                .UpdateCount
        );
    }

    /// <summary>A composed step cannot leave older or already-applied gradients usable after adoption.</summary>
    [Fact]
    public void ShouldRejectStaleGradientsWhenTrainStepHasAlreadyAdopted()
    {
        // Given: A successful backward from the current native generation.
        OptimizedExecution<float> native = Training<float>();
        TensorViewBinding input = View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        OptimizedExecutionBackwardResult<float> backward = native.Backward(
            Workload(Target<float>(false), false),
            native.Forward(
                Workload(input, false),
                input,
                "before",
                ForwardTarget(input, false),
                retainActivationCache: true
            ),
            Target<float>(false),
            "before"
        );

        // When: A full all-frozen step changes ownership without changing primary content.
        OptimizedExecutionStepResult<float> step = native.TrainStep(
            Workload(input, false),
            input,
            Target<float>(false),
            "step",
            OptimizedExecutionOptimizerTests.Frozen(native.ModelConfiguration)
        );

        // Then: Both the older gradients and the step's already-used gradients refuse reuse.
        Assert.Throws<ArgumentException>(() => native.ApplyOptimizer(backward));
        Assert.Throws<ArgumentException>(() => native.ApplyOptimizer(step.Backward));
        Assert.Equal(1UL, native.Snapshot.UpdateCount);
    }

    /// <summary>The next typed engine must be materializable before any model or optimizer state is adopted.</summary>
    [Theory]
    [InlineData("optimizer", Label = "native-optimizer")]
    [InlineData("native_train_step", Label = "native-training")]
    [InlineData("internal_train_step", Label = "internal-training")]
    public void ShouldPreserveStateCacheAndGradientWhenComputeMaterializationFails(string operation)
    {
        // Given: Zero input and unit targets produce a finite float.MaxValue bias candidate that overflows BF16.
        ModelConfiguration model = new(2, 2, 3, 1, 2, true, 1.0E-6);
        OptimizerConfiguration optimizer = new(
            OptimizerVariant.AdamW32,
            float.MaxValue,
            0.0,
            0.0,
            1.0E-8,
            0.0,
            new OptimizerVariantPayload()
        );
        OptimizedExecution<BFloat16> native = InitializedTraining<BFloat16>(model, Execution<BFloat16>(), optimizer);
        OptimizedTrainingState<BFloat16> owner =
            (OptimizedTrainingState<BFloat16>)
                typeof(OptimizedExecution<BFloat16>)
                    .GetField("training", BindingFlags.Instance | BindingFlags.NonPublic)!
                    .GetValue(native)!;
        OptimizedTrainingSnapshot<BFloat16> before = owner.Snapshot;
        TensorViewBinding input = View<BFloat16>([0.0F, 0.0F], 1, 2);
        TensorViewBinding target = View<BFloat16>([1.0F, 1.0F], 1, 2);
        OptimizedExecutionBackwardResult<BFloat16> backward = native.Backward(
            Workload(target, false),
            native.Forward(
                Workload(input, false),
                input,
                "gradient",
                ForwardTarget(input, false),
                retainActivationCache: true
            ),
            target,
            "gradient"
        );
        OptimizedExecutionForwardResult<BFloat16> retained = native.Forward(
            Workload(input, false),
            input,
            "retained",
            ForwardTarget(input, false),
            retainActivationCache: true
        );
        Action apply = operation switch
        {
            "optimizer" => () => native.ApplyOptimizer(backward),
            "native_train_step" => () => native.TrainStep(Workload(input, false), input, target, "failed-step"),
            "internal_train_step" => () =>
                owner.TrainStep(
                    Workload(input, false),
                    input,
                    target,
                    "failed-step",
                    FreezeSelection.Create(OptimizerCohortLayout.Create(ParameterShapePlan.Create(model)), [])
                ),
            _ => throw new ArgumentException("Unknown native failure test operation.", nameof(operation)),
        };

        // When: The existing compute conversion refuses the finite optimizer candidate.
        KernelException error = Assert.Throws<KernelException>(apply);

        // Then: The complete state and prior cache survive; the same gradients can be retried with every cohort frozen.
        Assert.Equal(KernelException.NonFinite, error.Code);
        Assert.Same(before, owner.Snapshot);
        Assert.NotNull(native.Backward(Workload(target, false), retained, target, "retained"));
        Assert.Equal(1UL, native.ApplyOptimizer(backward, OptimizedExecutionOptimizerTests.Frozen(model)).UpdateCount);
    }

    /// <summary>Missing optimizer state and null backward values are normal native argument refusals.</summary>
    [Fact]
    public void ShouldRefuseOptimizerApplicationWhenExecutionHasNoOptimizer()
    {
        // Given: Graph-only execution and a valid successful backward.
        OptimizedExecution<float> graph = OptimizedExecution.CreateGraph<float>(
            Model(),
            Execution<float>(),
            Parameters(Model())
        );
        TensorViewBinding input = View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        OptimizedExecutionBackwardResult<float> backward = graph.Backward(
            Workload(Target<float>(false), false),
            graph.Forward(
                Workload(input, false),
                input,
                "graph",
                ForwardTarget(input, false),
                retainActivationCache: true
            ),
            Target<float>(false),
            "graph"
        );

        // When: Optimizer application is requested without state or without a result.
        Assert.Throws<InvalidOperationException>(() => graph.ApplyOptimizer(backward));
        Assert.Throws<ArgumentNullException>(() => graph.ApplyOptimizer(null!));

        // Then: The graph stays optimizer-free and can still predict.
        Assert.Null(graph.Snapshot.UpdateCount);
        Assert.NotNull(
            graph.Predict(
                new Kamerton.Contracts.V1.Configuration.WorkloadConfiguration(
                    checked((int)input.Descriptor.Shape[0]),
                    null
                ),
                input,
                "after-refusal"
            )
        );
    }
}
