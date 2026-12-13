using System;
using System.Globalization;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>Standalone native optimizer application retains typed graph ownership and atomic adoption.</summary>
public sealed class OptimizedExecutionOptimizerTests
{
    /// <summary>
    /// Compares two-step native composition across storage, loss, bias and physically eligible q8 state.
    /// </summary>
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
        // Given: A selected exact storage/loss/optimizer/bias combination and the existing parameter fixtures.
        // When: The typed helper executes two split steps and two ordinary steps through real native owners.
        if (bfloat16)
        {
            VerifyComposition<BFloat16>(crossEntropy, hybrid, outputBias);
        }
        else
        {
            VerifyComposition<float>(crossEntropy, hybrid, outputBias);
        }

        // Then: The helper has checked every resulting primary bit, update count, retained value and reuse refusal.
    }

    /// <summary>Forward and prediction preserve current gradients, while every adopted registry revokes them.</summary>
    [Theory]
    [InlineData(false, Label = "active-update")]
    [InlineData(true, Label = "all-frozen-update")]
    public void ShouldRejectRepeatedGradientsWhenOptimizerAdoptsANewRegistry(bool allFrozen)
    {
        // Given: Current gradients and a later valid forward, with a prediction before optimizer application.
        OptimizedExecution<float> native = Training<float>();
        TensorViewBinding input = View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        OptimizedExecutionSnapshot before = native.Snapshot;
        OptimizedExecutionBackwardResult<float> backward = native.Backward(
            Workload(Target<float>(false), false),
            native.Forward(
                Workload(input, false),
                input,
                "gradient",
                ForwardTarget(input, false),
                retainActivationCache: true
            ),
            Target<float>(false),
            "gradient"
        );
        float[] gradientValues = backward.Gradients["input_projection.weight"].Values.ToArray();
        OptimizedExecutionForwardResult<float> forward = native.Forward(
            Workload(input, false),
            input,
            "retained",
            ForwardTarget(input, false),
            retainActivationCache: true
        );
        _ = native.Predict(
            new Kamerton.Contracts.V1.Configuration.WorkloadConfiguration(
                checked((int)input.Descriptor.Shape[0]),
                null
            ),
            input,
            "prediction"
        );

        // When: An optimizer apply advances registry ownership, including an all-frozen apply with unchanged content.
        OptimizedExecutionSnapshot after = native.ApplyOptimizer(
            backward,
            allFrozen ? Frozen(native.ModelConfiguration) : []
        );

        // Then: Old gradients and forward authority refuse without changing retained values.
        Assert.Equal(1UL, after.UpdateCount);
        Assert.NotEqual(before.ParameterGenerationId, after.ParameterGenerationId);
        if (allFrozen)
        {
            foreach (string name in before.Parameters.Keys)
            {
                Assert.Equal(before.Parameters[name].Values.ToArray(), after.Parameters[name].Values.ToArray());
            }
        }

        Assert.Throws<ArgumentException>(() => native.ApplyOptimizer(backward));
        Assert.Throws<KernelException>(() =>
            native.Backward(Workload(Target<float>(false), false), forward, Target<float>(false), "retained")
        );
        Assert.Equal(gradientValues, backward.Gradients["input_projection.weight"].Values.ToArray());
    }

    private static void VerifyComposition<TStorage>(bool crossEntropy, bool hybrid, bool outputBias)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        // Given: Equal caller-parameter lineages; the hybrid input matrix contains exactly 4096 elements.
        ModelConfiguration model = new(hybrid ? 2048 : 2, 2, 3, 1, 2, outputBias, 1.0E-6);
        OptimizerConfiguration optimizer = hybrid
            ? OptimizerFacadeTestContext.HybridOptimizer()
            : OptimizerFacadeTestContext.Optimizer();
        OptimizedExecution<TStorage> separate = ResumedTraining<TStorage>(
            model,
            Execution<TStorage>(),
            optimizer,
            Parameters(model, true)
        );
        OptimizedExecution<TStorage> combined = ResumedTraining<TStorage>(
            model,
            Execution<TStorage>(),
            optimizer,
            Parameters(model, true)
        );
        OptimizedExecutionSnapshot retained = separate.Snapshot;
        float[] retainedValues = retained.Parameters["input_projection.weight"].Values.ToArray();
        float[] values = new float[model.InputWidth];
        Array.Fill(values, 0.25F);
        TensorViewBinding input = View<TStorage>(values, 1, checked((ulong)model.InputWidth));
        OwnedTensorStorage<uint> classes = new([0U]);
        TensorViewBinding target = crossEntropy
            ? TensorViewBinding.Create(
                classes,
                TensorViewDescriptor.CreateContiguous(
                    new TensorShape([1]),
                    classes.Extent,
                    classes.Identity,
                    ElementDType.Unsigned32
                )
            )
            : View<TStorage>([0.5F, -0.25F], 1, 2);

        // When: The non-friend consumer runs forward/backward/apply twice, alongside ordinary TrainStep.
        for (int step = 0; step < 2; step++)
        {
            OptimizedExecutionSnapshot actual = OptimizedExecutionPublicConsumer.ApplySeparate(separate, input, target);
            OptimizedExecutionSnapshot expected = combined
                .TrainStep(Workload(input, crossEntropy), input, target, "combined")
                .Snapshot;

            // Then: Every primary bit and the optimizer-dependent second update agree.
            Assert.Equal(expected.ParameterGenerationId, actual.ParameterGenerationId);
            Assert.Equal(expected.UpdateCount, actual.UpdateCount);
            foreach ((string name, FloatTensor<float> tensor) in expected.Parameters)
            {
                Assert.Equal(
                    tensor.Values.ToArray().Select(BitConverter.SingleToUInt32Bits),
                    actual.Parameters[name].Values.ToArray().Select(BitConverter.SingleToUInt32Bits)
                );
                Assert.Same(actual.Parameters[name], separate.Snapshot.Parameters[name]);
            }
        }

        Assert.Equal(2UL, separate.Snapshot.UpdateCount);
        Assert.Equal(0UL, retained.UpdateCount);
        Assert.Equal(retainedValues, retained.Parameters["input_projection.weight"].Values.ToArray());
    }

    internal static string[] Frozen(ModelConfiguration model)
    {
        int count = checked((int)OptimizerCohortLayout.Create(ParameterShapePlan.Create(model)).CohortCount);
        return [.. Enumerable.Range(0, count).Select(value => value.ToString(CultureInfo.InvariantCulture))];
    }
}
