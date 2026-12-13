using System;
using Kamerton.Contracts.V1.Configuration;
using Xunit;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>Verifies shared immutable optimizer-configuration semantics.</summary>
public sealed class OptimizerConfigurationTests
{
    /// <summary>Verifies numeric configuration fields materialize exactly once to binary32.</summary>
    [Fact]
    public void ShouldMaterializeNumericFieldsOnceWhenConstructing()
    {
        // Given: finite binary64 inputs that are not all exactly representable in binary32.
        double learningRate = 0.10000000149011612;

        // When: the optimizer configuration is constructed.
        OptimizerConfiguration configuration = new(
            OptimizerVariant.AdamW32,
            learningRate,
            betaOne: 0.9,
            betaTwo: 0.95,
            optimizerEpsilon: 1e-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );

        // Then: the owned values are the binary32 materializations.
        Assert.Equal(
            BitConverter.SingleToInt32Bits((float)learningRate),
            BitConverter.SingleToInt32Bits(configuration.LearningRate)
        );
        Assert.Equal(0.9F, configuration.BetaOne);
        Assert.Equal(0.95F, configuration.BetaTwo);
        Assert.Equal(1e-8F, configuration.OptimizerEpsilon);
        Assert.Equal(0.1F, configuration.WeightDecay);
    }

    /// <summary>Verifies optimizer scalar domains after binary32 materialization.</summary>
    [Theory]
    [InlineData(0.0, 0.9, 0.95, 1e-8, 0.1, Label = "learning_rate_zero")]
    [InlineData(0.1, -0.0, 0.95, 1e-8, 0.1, Label = "beta_one_negative_zero")]
    [InlineData(0.1, 0.9, 1.0, 1e-8, 0.1, Label = "beta_two_one")]
    [InlineData(0.1, 0.9, 0.95, double.NaN, 0.1, Label = "epsilon_nan")]
    [InlineData(0.1, 0.9, 0.95, 1e-8, -0.0, Label = "weight_decay_negative_zero")]
    public void ShouldRejectInvalidNumericDomainWhenConstructing(
        double learningRate,
        double betaOne,
        double betaTwo,
        double optimizerEpsilon,
        double weightDecay
    )
    {
        // Given: one invalid numeric field in an otherwise complete optimizer configuration.

        // When: binary32 materialization and domain validation run.
        void Act()
        {
            _ = new OptimizerConfiguration(
                OptimizerVariant.AdamW32,
                learningRate,
                betaOne,
                betaTwo,
                optimizerEpsilon,
                weightDecay,
                new OptimizerVariantPayload()
            );
        }

        // Then: construction rejects the value without a default or correction.
        Assert.Throws<OptimizerConfigurationException>(Act);
    }

    /// <summary>Verifies the learning-rate and weight-decay cross-field constraint.</summary>
    [Fact]
    public void ShouldRejectDecayFractionWhenMaterializedProductIsNotBelowOne()
    {
        // Given: individually valid values whose decay fraction is one.

        // When: their cross-field product is validated.
        static void Act()
        {
            _ = new OptimizerConfiguration(
                OptimizerVariant.HybridBlockwiseAdamW8Bit,
                learningRate: 1.0,
                betaOne: 0.9,
                betaTwo: 0.95,
                optimizerEpsilon: 1e-8,
                weightDecay: 1.0,
                new OptimizerVariantPayload()
            );
        }

        // Then: the invalid combination is refused.
        Assert.Throws<OptimizerConfigurationException>(Act);
    }
}
