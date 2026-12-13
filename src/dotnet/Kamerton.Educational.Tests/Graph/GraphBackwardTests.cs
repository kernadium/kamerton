using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Kernels;
using Xunit;

namespace Kamerton.Educational.Tests.Graph;

/// <summary>Verifies complete GRAPH-001 reverse orchestration and gradient admission.</summary>
public sealed class WhenTheEducationalGraphRunsBackward
{
    /// <summary>Checks loss, source binding, and the complete canonical gradient inventory.</summary>
    [Fact]
    public void ShouldProduceEveryFp32GradientWhenGraphRunsBackward()
    {
        // Given: One fp32 forward cache with a finite MSE target.
        ModelConfiguration configuration = EducationalGraphTestFixture.Configuration(rmsEpsilon: 1.0);
        CachedForwardPass forward = new(configuration, EducationalExecutionProfile.Fp32Diagnostic, "batch-1");

        // When: The matching graph backward pass evaluates once.
        GraphBackwardResult result = forward.RunBackward(EducationalGraphTestFixture.Binary32([1.5F], [1, 1]));

        // Then: Every parameter has one finite fp32 gradient in canonical order.
        Assert.Equal(forward.Master.Count, result.GradientRegistry.Count);
        Assert.Same(forward.Master.ParameterGenerationId, result.GradientRegistry.SourceParameterGenerationId);
        Assert.Equal(ElementDType.Binary32, result.InputGradient.ElementDType);
        Assert.Equal(ElementDType.Binary32, result.Loss.ElementDType);
        for (int index = 0; index < forward.Master.Count; index++)
        {
            GradientRegistryEntry gradient = result.GradientRegistry[index];
            Assert.Equal(forward.Master[index].Name, gradient.Name);
            Assert.Equal(forward.Master[index].Tensor.Shape.Dimensions, gradient.Tensor.Shape.Dimensions);
            Assert.Equal(ElementDType.Binary32, gradient.Tensor.ElementDType);
            Assert.All(gradient.Tensor.GetReadOnlyStorage<float>().ToArray(), AssertFinite);
        }

        Assert.NotEqual(
            0.0F,
            ReadScalar(result.GradientRegistry.GetTensor(new ParameterName("output_projection.bias")))
        );
    }

    /// <summary>Pins mixed-precision activation-gradient storage without weakening fp32 gradients.</summary>
    [Fact]
    public void ShouldStoreMixedPrecisionGradientsWhenExecutionIsBfloat16()
    {
        // Given: One bf16 graph evaluation and matching MSE target.
        ModelConfiguration configuration = EducationalGraphTestFixture.Configuration(rmsEpsilon: 1.0);
        CachedForwardPass forward = new(configuration, EducationalExecutionProfile.Bfloat16Conformance, "batch-1");

        // When: Reverse evaluation crosses every declared bf16 store boundary.
        GraphBackwardResult result = forward.RunBackward(EducationalGraphTestFixture.Binary32([1.5F], [1, 1]));

        // Then: Activation gradients are bf16 while all admitted parameter gradients stay fp32.
        Assert.Equal(ElementDType.BFloat16, result.InputGradient.ElementDType);
        Assert.All(result.GradientRegistry, entry => Assert.Equal(ElementDType.Binary32, entry.Tensor.ElementDType));
        Assert.True(float.IsFinite(ReadScalar(result.Loss)));
    }

    /// <summary>Exercises the class-index loss and the bias-free conditional inventory.</summary>
    [Fact]
    public void ShouldOmitOutputBiasGradientWhenConfigurationIsBiasFree()
    {
        // Given: A two-class graph whose configured output head has no bias.
        ModelConfiguration configuration = EducationalGraphTestFixture.Configuration(
            outputBias: false,
            outputWidth: 2,
            rmsEpsilon: 1.0
        );
        CachedForwardPass forward = new(
            configuration,
            EducationalExecutionProfile.Fp32Diagnostic,
            "batch-2",
            LossIdentity.SoftmaxCrossEntropy
        );

        // When: Backward consumes one exact uint32 class index.
        GraphBackwardResult result = forward.RunBackward(EducationalGraphTestFixture.Unsigned32([1U], [1]));

        // Then: The loss is log(2), the inventory stays conditional, and no bias name appears.
        Assert.Equal(
            BitConverter.SingleToUInt32Bits(MathF.Log(2.0F)),
            BitConverter.SingleToUInt32Bits(ReadScalar(result.Loss))
        );
        Assert.DoesNotContain(result.GradientRegistry, entry => entry.Name.CanonicalName == "output_projection.bias");
        Assert.Equal(forward.Master.Count, result.GradientRegistry.Count);
    }

    /// <summary>Ensures target validation precedes the atomic one-use cache transition.</summary>
    [Fact]
    public void ShouldPreserveCacheAuthorityWhenTargetValidationFails()
    {
        // Given: One valid forward cache and one invalid-width target.
        ModelConfiguration configuration = EducationalGraphTestFixture.Configuration();
        CachedForwardPass forward = new(configuration, EducationalExecutionProfile.Fp32Diagnostic, "batch-3");

        // When: An invalid target is refused, then one valid backward succeeds, then reuse is tried.
        OperatorException invalid = Assert.Throws<OperatorException>(() =>
            forward.RunBackward(EducationalGraphTestFixture.Binary32([0.0F, 1.0F], [1, 2]))
        );
        _ = forward.RunBackward(EducationalGraphTestFixture.Binary32([1.5F], [1, 1]));
        OperatorException reused = Assert.Throws<OperatorException>(() =>
            forward.RunBackward(EducationalGraphTestFixture.Binary32([1.5F], [1, 1]))
        );

        // Then: Structural refusal leaves authority intact, while successful use consumes it.
        Assert.Equal(OperatorException.ShapeMismatch, invalid.Code);
        Assert.Equal(OperatorException.StaleOrMissingCache, reused.Code);
    }

    private sealed class CachedForwardPass
    {
        private readonly ModelConfiguration configuration;
        private readonly string batchIdentity;
        private readonly LossIdentity loss;
        private readonly ValidatedExecutionConfiguration execution;
        private readonly ComputeParameterRegistry compute;
        private readonly GraphForwardResult forward;

        internal CachedForwardPass(
            ModelConfiguration configuration,
            EducationalExecutionProfile profile,
            string batchIdentity,
            LossIdentity loss = LossIdentity.MeanSquaredError
        )
        {
            this.configuration = configuration;
            this.batchIdentity = batchIdentity;
            this.loss = loss;
            Master = EducationalGraphTestFixture.MasterParameters(configuration);
            execution = EducationalGraphTestFixture.Execution(profile);
            compute = ComputeParameterRegistry.Create(
                configuration,
                Master,
                execution,
                new Model(configuration, profile)
            );
            forward = GraphForward.Execute(
                configuration,
                EducationalGraphTestFixture.Workload(loss),
                compute,
                EducationalGraphTestFixture.Binary32([2.0F], [1, 1]),
                batchIdentity,
                execution
            );
        }

        internal ParameterRegistry Master { get; }

        internal GraphBackwardResult RunBackward(TensorView target)
        {
            return GraphBackward.Execute(
                configuration,
                EducationalGraphTestFixture.Workload(loss),
                Master,
                compute,
                forward.ActivationCache,
                target,
                batchIdentity,
                execution
            );
        }
    }

    private static void AssertFinite(float value)
    {
        Assert.True(float.IsFinite(value));
    }

    private static float ReadScalar(TensorView tensor)
    {
        ReadOnlySpan<float> storage = tensor.GetReadOnlyStorage<float>();
        int storageIndex = tensor.Shape.Rank == 0 ? tensor.GetStorageIndex([]) : tensor.GetStorageIndex([0UL]);
        return storage[storageIndex];
    }
}
