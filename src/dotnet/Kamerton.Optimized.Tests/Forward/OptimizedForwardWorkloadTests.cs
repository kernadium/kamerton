using System;
using System.Numerics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Forward;

/// <summary>Verifies independent loss/cache requests and exact workload joins through the typed native API.</summary>
public sealed class OptimizedForwardWorkloadTests
{
    /// <summary>Exercises all four loss/cache combinations with both storage and loss variants.</summary>
    [Theory]
    [MemberData(nameof(ExecutionMatrixData.ForwardWorkloadCases), MemberType = typeof(ExecutionMatrixData))]
    public void ShouldComputeIndependentLossAndCacheWhenWorkloadIsExplicit(
        bool bfloat16,
        bool crossEntropy,
        bool capture
    )
    {
        // Given: One graph with an explicit prediction workload and a separate loss workload.
        // When: Native forward independently selects scalar loss and retained-cache outputs.
        if (bfloat16)
        {
            VerifyCombinations<BFloat16>(crossEntropy, capture);
        }
        else
        {
            VerifyCombinations<float>(crossEntropy, capture);
        }

        // Then: The verifier checks original output bits, optional result presence and exact cache joins.
    }

    /// <summary>Verifies loss refusals and workload mismatch cannot publish over an earlier matching cache.</summary>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public void ShouldPreservePriorCacheWhenForwardLossOrWorkloadAdmissionFails(bool bfloat16)
    {
        // Given: A successful loss-configured native forward and a finite target whose loss overflows.
        // When: Optional-target, loss-evaluation and workload-identity refusals occur before publication.
        if (bfloat16)
        {
            VerifyFailure<BFloat16>();
        }
        else
        {
            VerifyFailure<float>();
        }

        // Then: The verifier completes the retained cache using a separately supplied different target.
    }

    private static void VerifyCombinations<TStorage>(bool crossEntropy, bool capture)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ModelConfiguration model = Model();
        OptimizedExecution<TStorage> native = OptimizedExecution.CreateGraph<TStorage>(
            model,
            Execution<TStorage>(),
            Parameters(model)
        );
        WorkloadConfiguration predictionWorkload = new(2, null);
        WorkloadConfiguration lossWorkload = new(
            2,
            crossEntropy ? LossIdentity.SoftmaxCrossEntropy : LossIdentity.MeanSquaredError
        );
        TensorViewBinding input = View<TStorage>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        TensorViewBinding target = Target<TStorage>(crossEntropy);
        OptimizedExecutionForwardResult<TStorage> prediction = native.Forward(
            predictionWorkload,
            input,
            "prediction",
            retainActivationCache: capture
        );
        KernelException noLossReverse = Assert.Throws<KernelException>(() =>
            native.Backward(lossWorkload, prediction, target, "prediction")
        );
        OptimizedExecutionForwardResult<TStorage> forward = native.Forward(
            lossWorkload,
            input,
            "loss",
            target,
            capture
        );

        Assert.Equal(prediction.Output.Values.ToArray(), forward.Output.Values.ToArray());
        Assert.Null(prediction.Loss);
        Assert.NotNull(forward.Loss);
        Assert.Equal(capture, prediction.HasActivationCache);
        Assert.Equal(capture, forward.HasActivationCache);
        Assert.Equal(KernelException.StaleOrMissingCache, noLossReverse.Code);
        if (capture)
        {
            OptimizedExecutionBackwardResult<TStorage> backward = native.Backward(
                lossWorkload,
                forward,
                target,
                "loss"
            );
            Assert.Equal(
                BitConverter.SingleToUInt32Bits(forward.Loss.Value),
                BitConverter.SingleToUInt32Bits(backward.Loss)
            );
        }
        else
        {
            Assert.Null(forward.ActivationCache);
            Assert.Throws<KernelException>(() => native.Backward(lossWorkload, forward, target, "loss"));
        }
    }

    private static void VerifyFailure<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ModelConfiguration model = Model();
        OptimizedExecution<TStorage> native = OptimizedExecution.CreateGraph<TStorage>(
            model,
            Execution<TStorage>(),
            Parameters(model)
        );
        WorkloadConfiguration workload = new(2, LossIdentity.MeanSquaredError);
        TensorViewBinding input = View<TStorage>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        OptimizedExecutionForwardResult<TStorage> retained = native.Forward(
            workload,
            input,
            "retained",
            Target<TStorage>(false),
            true
        );
        float maximum = BitConverter.UInt32BitsToSingle(0x7F7F0000U);
        Assert.Throws<ArgumentException>(() => native.Forward(workload, input, "missing-target"));
        Assert.Throws<ArgumentException>(() =>
            native.Forward(new WorkloadConfiguration(2, null), input, "extra-target", Target<TStorage>(false))
        );
        Assert.Throws<KernelException>(() =>
            native.Forward(
                workload,
                input,
                "overflow",
                View<TStorage>([maximum, maximum, maximum, maximum], 2, 2),
                true
            )
        );
        Assert.Throws<KernelException>(() =>
            native.Backward(
                new WorkloadConfiguration(1, workload.LossIdentity),
                retained,
                Target<TStorage>(false),
                "retained"
            )
        );
        OptimizedExecutionBackwardResult<TStorage> backward = native.Backward(
            workload,
            retained,
            View<TStorage>([1F, 1F, 1F, 1F], 2, 2),
            "retained"
        );
        Assert.NotEqual(retained.Loss, backward.Loss);
        Assert.True(float.IsFinite(backward.Loss));
    }
}
