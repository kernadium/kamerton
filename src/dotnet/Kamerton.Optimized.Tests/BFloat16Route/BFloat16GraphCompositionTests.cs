using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.KernelSet;
using Kamerton.Optimized.Tests.Kernels;
using Xunit;
using static Kamerton.Optimized.Tests.BFloat16Route.BFloat16GraphTestContext;
using static Kamerton.Optimized.Tests.Graph.OptimizedGraphKnownAnswerData;
using static Kamerton.Optimized.Tests.Graph.OptimizedGraphTestContext;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Tests.BFloat16Route;

/// <summary>Verifies the actual typed graph, retained compute parameters, and cache authority.</summary>
public sealed class BFloat16GraphCompositionTests
{
    /// <summary>Verifies real forward and prediction share the raw-gate compound graph topology.</summary>
    [Theory]
    [InlineData(LossIdentity.MeanSquaredError, false, Label = "mse_without_bias")]
    [InlineData(LossIdentity.MeanSquaredError, true, Label = "mse_with_bias")]
    [InlineData(LossIdentity.SoftmaxCrossEntropy, false, Label = "cross_entropy_without_bias")]
    [InlineData(LossIdentity.SoftmaxCrossEntropy, true, Label = "cross_entropy_with_bias")]
    public void ShouldRetainOnlyRawGateWhenCompoundBFloat16GraphRuns(LossIdentity loss, bool outputBias)
    {
        // Given: Unit normalized inputs and exact up=3, gate=-4, with a zero down projection.
        ConfigurationRecord source = OptimizedKernelTestContext.CreateConfiguration(
            loss,
            outputBias,
            rmsEpsilon: 3.0,
            intermediateWidth: 1
        );
        ConfigurationRecord configuration = ConfigurationValidator.Validate(
            new ConfigurationCandidate(
                ConfigurationRecord.ContractId,
                source.ModelConfiguration,
                source.WorkloadConfiguration,
                source.OptimizerConfiguration,
                ExecutionConfigurations.BFloat16Route
            )
        );
        OptimizedGraphEngine<BFloat16> engine = CreateGraphEngine<BFloat16>(configuration, descriptor =>
            descriptor.GraphRole switch
            {
                GraphParameterRole.BlockUpProjectionWeight => [3.0F, 0.0F],
                GraphParameterRole.BlockGateProjectionWeight => [-4.0F, 0.0F],
                _ when descriptor.Kind == ParameterKind.NormalizationScale =>
                [
                    .. Enumerable.Repeat(2.0F, checked((int)descriptor.Shape.ElementCount)),
                ],
                _ => ValuesFor(descriptor),
            }
        );

        // When: Prediction and cache-producing forward execute the same graph, followed by its real backward.
        FloatTensor<BFloat16> prediction = engine.Predict(
            new Kamerton.Contracts.V1.Configuration.WorkloadConfiguration(
                checked((int)View([1.0F, 1.0F], 1, 2).Descriptor.Shape[0]),
                null
            ),
            View([1.0F, 1.0F], 1, 2),
            "prediction"
        );
        OptimizedGraphForwardResult<BFloat16> forward = engine.Forward(
            configuration.WorkloadConfiguration!,
            View([1.0F, 1.0F], 1, 2),
            "compound"
        );
        TensorViewBinding target =
            loss == LossIdentity.MeanSquaredError
                ? View([0.0F, 0.0F], 1, 2)
                : OptimizedKernelTestContext.ContiguousClassIndex([0], [1]);
        OptimizedGraphBackwardResult<BFloat16> backward = engine.Backward(
            configuration.WorkloadConfiguration!,
            forward.ActivationCache,
            target,
            "compound"
        );

        // Then: 3*SiLU(-4) stores BE5D, not the two-store BE5C, with no graph-only SiLU cache or receipt.
        OptimizedBlockActivation<BFloat16> block = Assert.Single(forward.ActivationCache.Blocks);
        AssertBits([0xBE5D_0000U], block.GatedActivation);
        AssertBits([0x4040_0000U], block.SwiGlu.UpProjection);
        AssertBits([0xC080_0000U], block.SwiGlu.GateProjection);
        Assert.Null(typeof(OptimizedBlockActivation<BFloat16>).GetProperty("Silu"));
        Assert.Null(
            typeof(SwiGluForwardCache<BFloat16>).GetProperty(
                "SiluGate",
                System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic
            )
        );
        Assert.DoesNotContain("silu_forward", forward.Receipt.KernelOperations);
        Assert.DoesNotContain("silu_backward", backward.Receipt.KernelOperations);
        Assert.Equal(prediction.Values.ToArray(), forward.Output.Values.ToArray());
        Assert.Equal(engine.Parameters.Count, backward.Gradients.Count);
        Assert.Equal(
            KernelException.StaleOrMissingCache,
            Assert
                .Throws<KernelException>(() =>
                    engine.Backward(configuration.WorkloadConfiguration!, forward.ActivationCache, target, "compound")
                )
                .Code
        );
    }

    /// <summary>Verifies nonzero two-block graphs against independently computed canonical stores.</summary>
    [Theory]
    [InlineData(LossIdentity.MeanSquaredError, false, Label = "mse_without_bias")]
    [InlineData(LossIdentity.MeanSquaredError, true, Label = "mse_with_bias")]
    [InlineData(LossIdentity.SoftmaxCrossEntropy, false, Label = "cross_entropy_without_bias")]
    [InlineData(LossIdentity.SoftmaxCrossEntropy, true, Label = "cross_entropy_with_bias")]
    public void ShouldMatchCanonicalStoresAndBoundaryGradientsWhenBFloat16GraphRuns(LossIdentity loss, bool outputBias)
    {
        // Given: The same nonzero two-row, two-block fixture and independently evaluated BF16 answers.
        ConfigurationRecord configuration = BFloat16GraphTestContext.Configuration(loss, outputBias);
        OptimizedGraphEngine<BFloat16> engine = CreateGraphEngine<BFloat16>(configuration, ParameterValues);
        BFloat16GraphKnownAnswer expected = BFloat16GraphKnownAnswerData.Get(loss, outputBias);

        // When: The ordinary graph executes both phases with typed activation stores.
        OptimizedGraphForwardResult<BFloat16> forward = engine.Forward(
            configuration.WorkloadConfiguration!,
            View(Input, 2, 2),
            "bf16_batch"
        );
        TensorViewBinding target =
            loss == LossIdentity.MeanSquaredError
                ? View(MeanSquaredErrorTarget, 2, 2)
                : OptimizedKernelTestContext.ContiguousClassIndex(ClassIndexTarget, [2]);
        OptimizedGraphBackwardResult<BFloat16> backward = engine.Backward(
            configuration.WorkloadConfiguration!,
            forward.ActivationCache,
            target,
            "bf16_batch"
        );

        // Then: Exact activation and boundary-matrix bits match, while loss and all primary gradients stay fp32.
        AssertBits(expected.Output, forward.Output);
        AssertBits(expected.InputGradient, backward.InputGradient);
        AssertBits(expected.InputWeightGradient, backward.Gradients.Get("input_projection.weight"));
        AssertBits(expected.OutputWeightGradient, backward.Gradients.Get("output_projection.weight"));
        Assert.Equal(engine.Parameters.Count, backward.Gradients.Count);
        Assert.Equal(ElementDType.Binary32, TensorViewBinding.Create(backward.Loss).Descriptor.ElementDType);
        foreach (OptimizedGradientEntry gradient in backward.Gradients)
        {
            Assert.Equal(ElementDType.Binary32, TensorViewBinding.Create(gradient.Tensor).Descriptor.ElementDType);
            Assert.All(gradient.Tensor.Values.ToArray(), value => Assert.True(float.IsFinite(value)));
        }

        Assert.Equal(forward.Receipt.Route, backward.Receipt.Route);
    }

    /// <summary>Verifies compute copies belong to a generation and never replace primary storage.</summary>
    [Fact]
    public void ShouldReuseComputeParametersWhenForwardRepeatsWithinOneGeneration()
    {
        // Given: FP32 primary parameters containing values not exactly representable in BF16.
        ConfigurationRecord configuration = BFloat16GraphTestContext.Configuration();
        OptimizedGraphEngine<BFloat16> engine = CreateGraphEngine<BFloat16>(configuration, ParameterValues);
        FloatTensor primary = engine.Parameters.Get("output_projection.weight").BindDirectBinary32("Primary");
        float[] before = primary.Values.ToArray();

        // When: Two forwards retain their own activations while sharing immutable compute weights.
        OptimizedActivationCache<BFloat16> first = engine
            .Forward(configuration.WorkloadConfiguration!, View(Input, 2, 2), "first")
            .ActivationCache;
        OptimizedActivationCache<BFloat16> second = engine
            .Forward(configuration.WorkloadConfiguration!, View(Input, 2, 2), "second")
            .ActivationCache;
        DenseForwardCache<BFloat16> firstHead = Assert.IsAssignableFrom<DenseForwardCache<BFloat16>>(
            first.FinalActivation.DenseOutput
        );
        DenseForwardCache<BFloat16> secondHead = Assert.IsAssignableFrom<DenseForwardCache<BFloat16>>(
            second.FinalActivation.DenseOutput
        );

        // Then: Compute weights share one BF16 allocation, and primary values/statistics remain fp32.
        Assert.Same(firstHead.Weight.StorageIdentity, secondHead.Weight.StorageIdentity);
        Assert.NotSame(primary.StorageIdentity, firstHead.Weight.StorageIdentity);
        Assert.Equal(before, primary.Values.ToArray());
        Assert.NotEqual(before[0], float.CreateChecked(firstHead.Weight.Values[0]));
        foreach (OptimizedBlockActivation<BFloat16> block in second.Blocks)
        {
            Assert.Equal(ElementDType.BFloat16, TensorViewBinding.Create(block.Normalized).Descriptor.ElementDType);
            Assert.Equal(
                ElementDType.Binary32,
                TensorViewBinding.Create(block.Normalization.MeanSquare).Descriptor.ElementDType
            );
            Assert.Equal(
                ElementDType.Binary32,
                TensorViewBinding.Create(block.Normalization.InverseRootMeanSquare).Descriptor.ElementDType
            );
        }
    }

    /// <summary>Verifies dtype failure leaves the typed cache usable once, without permitting replay.</summary>
    [Fact]
    public void ShouldRetainCacheAfterRefusalWhenBFloat16BackwardReceivesFloat32Target()
    {
        // Given: A live BF16 forward cache and an incorrectly typed target.
        OptimizedGraphEngine<BFloat16> engine = CreateGraphEngine<BFloat16>(
            BFloat16GraphTestContext.Configuration(),
            ParameterValues
        );
        OptimizedActivationCache<BFloat16> cache = engine
            .Forward(BFloat16GraphTestContext.Configuration().WorkloadConfiguration!, View(Input, 2, 2), "batch")
            .ActivationCache;

        // When: The first attempt refuses, the corrected attempt completes, and a third attempts replay.
        KernelException wrongType = Assert.Throws<KernelException>(() =>
            engine.Backward(
                BFloat16GraphTestContext.Configuration().WorkloadConfiguration!,
                cache,
                OptimizedKernelTestContext.ContiguousView(MeanSquaredErrorTarget, [2, 2]),
                "batch"
            )
        );
        _ = engine.Backward(
            BFloat16GraphTestContext.Configuration().WorkloadConfiguration!,
            cache,
            View(MeanSquaredErrorTarget, 2, 2),
            "batch"
        );
        KernelException replay = Assert.Throws<KernelException>(() =>
            engine.Backward(
                BFloat16GraphTestContext.Configuration().WorkloadConfiguration!,
                cache,
                View(MeanSquaredErrorTarget, 2, 2),
                "batch"
            )
        );

        // Then: Type checking is exact, failure is atomic, and successful reverse consumes authority.
        Assert.Equal(KernelException.UnsupportedViewOrDType, wrongType.Code);
        Assert.Equal(KernelException.StaleOrMissingCache, replay.Code);
    }
}
