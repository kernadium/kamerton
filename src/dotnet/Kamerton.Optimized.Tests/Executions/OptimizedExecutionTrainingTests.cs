using System;
using System.Numerics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.Optimized.Tests.Optimizer;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>
/// Native training proves real multi-step composition and preserves existing failure-atomic ownership.
/// </summary>
public sealed class OptimizedExecutionTrainingTests
{
    /// <summary>Verifies both storage routes consume real AdamW32 and threshold-crossing q8 training state.</summary>
    /// <param name="bfloat16">Whether the graph stores BF16 intermediates.</param>
    /// <param name="hybrid">Whether the optimizer owns a genuinely quantized matrix.</param>
    [Theory]
    [InlineData(false, false, Label = "fp32-adamw32")]
    [InlineData(false, true, Label = "fp32-hybrid-q8")]
    [InlineData(true, false, Label = "bf16-adamw32")]
    [InlineData(true, true, Label = "bf16-hybrid-q8")]
    public void ShouldAdvanceCoherentGenerationsWhenNativeTrainingRunsTwice(bool bfloat16, bool hybrid)
    {
        // Given: Existing initialized model fixtures, including the unchanged true-q8 threshold case.
        Action run = bfloat16 ? () => VerifyTwoSteps<BFloat16>(hybrid) : () => VerifyTwoSteps<float>(hybrid);

        // When: The selected public storage route executes two complete steps.
        Exception? failure = Record.Exception(run);

        // Then: Every generation, state and retained-storage assertion in the typed verification passes.
        Assert.Null(failure);
    }

    /// <summary>Verifies failed private training never consumes a public cache or replaces primary values.</summary>
    /// <param name="bfloat16">Whether retained cache values use BF16 storage.</param>
    [Theory]
    [InlineData(false, Label = "fp32-failure-atomic")]
    [InlineData(true, Label = "bf16-failure-atomic")]
    public void ShouldPreserveStateAndCacheWhenNativeTrainingFails(bool bfloat16)
    {
        // Given: A public forward cache retained across a malformed training attempt.
        Action run = bfloat16 ? VerifyFailure<BFloat16> : VerifyFailure<float>;

        // When: A native step fails target-shape validation inside the private graph composition.
        Exception? failure = Record.Exception(run);

        // Then: All unchanged-generation and still-usable-cache checks pass for the selected dtype.
        Assert.Null(failure);
    }

    /// <summary>Verifies fresh native initialization composes with optimizer creation and ordinary training.</summary>
    [Fact]
    public void ShouldTrainFreshStateWhenNativeInitializationIncludesOptimizer()
    {
        // Given: A caller-identified initialization lineage and exact public BF16 training configuration.
        OptimizedExecution<BFloat16> execution = InitializedTraining<BFloat16>(
            Model(),
            Execution<BFloat16>(),
            OptimizerFacadeTestContext.Optimizer()
        );
        OptimizedExecutionSnapshot before = execution.Snapshot;

        // When: The ordinary native method advances its freshly initialized training state.
        OptimizedExecutionStepResult<BFloat16> result = execution.TrainStep(
            Workload(View<BFloat16>(OptimizedGraphKnownAnswerData.Input, 2, 2), false),
            View<BFloat16>(OptimizedGraphKnownAnswerData.Input, 2, 2),
            Target<BFloat16>(false),
            "initialized"
        );

        // Then: Exactly one update binds the original generation, and the declared optimizer is retained.
        Assert.Equal(0UL, before.UpdateCount);
        Assert.Equal(1UL, result.Snapshot.UpdateCount);
        Assert.Equal(before.ParameterGenerationId, result.Backward.ParameterGenerationId);
        Assert.Equal(OptimizerVariant.AdamW32, execution.OptimizerConfiguration!.OptimizerVariant);
    }

    /// <summary>Verifies malformed freeze selection refuses before changing native state or cache.</summary>
    [Fact]
    public void ShouldPreserveGenerationWhenNativeFreezeSelectionIsInvalid()
    {
        // Given: A current native generation and an exposed matching cache.
        OptimizedExecution<float> execution = Training<float>();
        OptimizedExecutionSnapshot before = execution.Snapshot;
        TensorViewBinding input = View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        TensorViewBinding target = Target<float>(false);
        OptimizedExecutionForwardResult<float> forward = execution.Forward(
            Workload(input, false),
            input,
            "retained",
            ForwardTarget(input, false),
            retainActivationCache: true
        );

        // When: An unsorted duplicate selection reaches the existing freeze admission.
        Assert.Throws<OptimizerException>(() =>
            execution.TrainStep(Workload(input, false), input, target, "invalid", ["1", "1"])
        );

        // Then: No update occurs and the original reverse authority remains valid.
        Assert.Equal(before.ParameterGenerationId, execution.Snapshot.ParameterGenerationId);
        Assert.Equal(0UL, execution.Snapshot.UpdateCount);
        Assert.NotNull(execution.Backward(Workload(target, false), forward, target, "retained"));
    }

    private static void VerifyTwoSteps<TStorage>(bool hybrid)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedExecution<TStorage> execution = Training<TStorage>(hybrid);
        OptimizedExecutionSnapshot before = execution.Snapshot;
        float[] inputs = hybrid
            ? new float[execution.ModelConfiguration.InputWidth]
            : OptimizedGraphKnownAnswerData.Input;
        if (hybrid)
        {
            inputs[0] = 1.0F;
            inputs[1] = 2.0F;
        }

        TensorViewBinding input = View<TStorage>(
            inputs,
            hybrid ? 1UL : 2UL,
            (ulong)execution.ModelConfiguration.InputWidth
        );
        TensorViewBinding target = hybrid ? View<TStorage>([0.25F, -0.5F], 1, 2) : Target<TStorage>(false);
        OptimizedExecutionForwardResult<TStorage> stale = execution.Forward(
            Workload(input, false),
            input,
            "before",
            ForwardTarget(input, false),
            retainActivationCache: true
        );
        float[] retained = before.Parameters["input_projection.weight"].Values.ToArray();
        OptimizedExecutionStepResult<TStorage> first = execution.TrainStep(
            Workload(input, false),
            input,
            target,
            "first"
        );
        OptimizedExecutionStepResult<TStorage> second = execution.TrainStep(
            Workload(input, false),
            input,
            target,
            "second"
        );
        Assert.Equal(before.ParameterGenerationId, first.Backward.ParameterGenerationId);
        Assert.Equal(first.Snapshot.ParameterGenerationId, second.Backward.ParameterGenerationId);
        Assert.Equal(second.Snapshot.ParameterGenerationId, execution.Snapshot.ParameterGenerationId);
        Assert.Equal(2UL, execution.Snapshot.UpdateCount);
        Assert.Equal(0UL, before.UpdateCount);
        Assert.NotEqual(before.ParameterGenerationId, second.Snapshot.ParameterGenerationId);
        Assert.Equal(retained, before.Parameters["input_projection.weight"].Values.ToArray());
        Assert.Same(
            second.Snapshot.Parameters["input_projection.weight"],
            execution.Snapshot.Parameters["input_projection.weight"]
        );
        Assert.Throws<KernelException>(() => execution.Backward(Workload(target, false), stale, target, "before"));
        Assert.True(float.IsFinite(first.Backward.Loss));
        Assert.True(float.IsFinite(second.Backward.Loss));
    }

    private static void VerifyFailure<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedExecution<TStorage> execution = Training<TStorage>();
        OptimizedExecutionSnapshot before = execution.Snapshot;
        TensorViewBinding input = View<TStorage>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        OptimizedExecutionForwardResult<TStorage> forward = execution.Forward(
            Workload(input, false),
            input,
            "retained",
            ForwardTarget(input, false),
            retainActivationCache: true
        );
        Assert.Throws<KernelException>(() =>
            execution.TrainStep(Workload(input, false), input, View<TStorage>([0.0F], 1), "invalid")
        );
        Assert.Equal(before.ParameterGenerationId, execution.Snapshot.ParameterGenerationId);
        Assert.Same(
            before.Parameters["input_projection.weight"],
            execution.Snapshot.Parameters["input_projection.weight"]
        );
        Assert.Equal(0UL, execution.Snapshot.UpdateCount);
        Assert.NotNull(
            execution.Backward(Workload(Target<TStorage>(false), false), forward, Target<TStorage>(false), "retained")
        );
    }
}
