using System;
using System.Linq;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Tests.Graph;
using Kamerton.Educational.Tests.Tensor.View;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;

namespace Kamerton.Educational.Tests.Forward;

/// <summary>Verifies independent loss/cache requests and exact workload joins through the native graph API.</summary>
public sealed class EducationalForwardWorkloadTests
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
        // Given: One graph owner with a separate model and explicit prediction/loss workloads.
        EducationalExecution native = Create(bfloat16);
        WorkloadConfiguration predictionWorkload = new(1, null);
        WorkloadConfiguration lossWorkload = new(
            1,
            crossEntropy ? LossIdentity.SoftmaxCrossEntropy : LossIdentity.MeanSquaredError
        );
        TensorView input = EducationalGraphTestFixture.Binary32([2.0F], [1, 1]);
        TensorView target = Target(crossEntropy);

        // When: Prediction and loss-bearing forward independently select whether to retain a cache.
        EducationalExecutionForwardResult prediction = native.Forward(
            predictionWorkload,
            input,
            "prediction",
            retainActivationCache: capture
        );
        OperatorException noLossReverse = Assert.Throws<OperatorException>(() =>
            native.Backward(lossWorkload, prediction, target, "prediction")
        );
        EducationalExecutionForwardResult forward = native.Forward(lossWorkload, input, "loss", target, capture);

        // Then: Output bits agree, only requested values exist, and null-loss caches never gain reverse authority.
        TensorBitAssertions.Equal(prediction.Output, forward.Output);
        Assert.Null(prediction.Loss);
        Assert.NotNull(forward.Loss);
        Assert.Equal(capture, prediction.HasActivationCache);
        Assert.Equal(capture, forward.HasActivationCache);
        Assert.Equal(OperatorException.StaleOrMissingCache, noLossReverse.Code);
        if (capture)
        {
            EducationalExecutionBackwardResult backward = native.Backward(lossWorkload, forward, target, "loss");
            Assert.Equal(
                BitConverter.SingleToUInt32Bits(forward.Loss.Value),
                BitConverter.SingleToUInt32Bits(backward.Loss)
            );
        }
        else
        {
            Assert.Null(forward.ActivationCache);
            Assert.Throws<OperatorException>(() => native.Backward(lossWorkload, forward, target, "loss"));
        }
    }

    /// <summary>Verifies loss evaluation refusals and workload mismatch preserve an earlier matching cache.</summary>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public void ShouldPreservePriorCacheWhenForwardLossOrWorkloadAdmissionFails(bool bfloat16)
    {
        // Given: One successful loss-configured forward and a deliberately overflowing finite target.
        EducationalExecution native = Create(bfloat16);
        WorkloadConfiguration workload = new(1, LossIdentity.MeanSquaredError);
        TensorView input = EducationalGraphTestFixture.Binary32([2.0F], [1, 1]);
        EducationalExecutionForwardResult retained = native.Forward(workload, input, "retained", Target(false), true);

        // When: Invalid optional-target combinations and a later loss failure are refused.
        Assert.Throws<ArgumentException>(() => native.Forward(workload, input, "missing-target"));
        Assert.Throws<ArgumentException>(() =>
            native.Forward(new WorkloadConfiguration(1, null), input, "extra-target", Target(false))
        );
        Assert.ThrowsAny<ArithmeticException>(() =>
            native.Forward(workload, input, "overflow", Values([float.MaxValue, float.MaxValue], 1, 2), true)
        );
        Assert.Throws<OperatorException>(() =>
            native.Backward(new WorkloadConfiguration(2, workload.LossIdentity), retained, Target(false), "retained")
        );

        // Then: The original exact workload still completes, using a separately supplied different target.
        EducationalExecutionBackwardResult backward = native.Backward(
            workload,
            retained,
            Values([1F, 1F], 1, 2),
            "retained"
        );
        Assert.NotEqual(retained.Loss, backward.Loss);
        Assert.True(float.IsFinite(backward.Loss));
    }

    private static EducationalExecution Create(bool bfloat16)
    {
        ModelConfiguration model = EducationalGraphTestFixture.Configuration(outputWidth: 2);
        ParameterRegistry parameters = EducationalGraphTestFixture.MasterParameters(model);
        return EducationalExecution.CreateGraph(
            model,
            Execution(bfloat16),
            parameters.ToDictionary(entry => entry.Name.CanonicalName, entry => entry.Tensor, StringComparer.Ordinal)
        );
    }
}
