using System;
using Kamerton.Contracts.V1.Configuration;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer;

/// <summary>Verifies the closed materialized OPT-STATE-001 configuration.</summary>
public sealed class OptimizerConfigurationTests
{
    /// <summary>Verifies both mandatory variants retain every materialized field.</summary>
    /// <param name="variantValue">The optimizer enum value.</param>
    /// <param name="expectedId">The exact protected variant identifier.</param>
    [Theory]
    [InlineData(0, "adamw32", Label = "adamw32")]
    [InlineData(1, "hybrid_blockwise_adamw8bit", Label = "hybrid-q8")]
    public void ShouldRetainFieldsWhenConfigurationIsValid(int variantValue, string expectedId)
    {
        // Given: A complete configuration with values not exactly representable in binary32
        OptimizerVariant variant = (OptimizerVariant)variantValue;
        OptimizerVariantPayload payload = new();

        // When: The configuration materializes and validates every required numeric field
        OptimizerConfiguration configuration = new(
            variant,
            learningRate: 0.0100000001,
            betaOne: 0.9000000001,
            betaTwo: 0.9900000001,
            optimizerEpsilon: 1.00000001E-8,
            weightDecay: 0.1000000001,
            payload
        );

        // Then: It retains the exact variant and one binary32 value per numeric field
        Assert.Equal(expectedId, OptimizerVariantContract.GetId(configuration.OptimizerVariant));
        Assert.Equal(unchecked((int)0x3C23D70A), BitConverter.SingleToInt32Bits(configuration.LearningRate));
        Assert.Equal((float)0.9000000001, configuration.BetaOne);
        Assert.Equal((float)0.9900000001, configuration.BetaTwo);
        Assert.Equal((float)1.00000001E-8, configuration.OptimizerEpsilon);
        Assert.Equal((float)0.1000000001, configuration.WeightDecay);
        Assert.Same(payload, configuration.VariantPayload);
    }

    /// <summary>Verifies exact positive zero is valid for the nonnegative domains.</summary>
    [Fact]
    public void ShouldAcceptPositiveZeroWhenBetaAndDecayPermitIt()
    {
        // Given: Exact positive-zero beta values and weight decay
        const double PositiveZero = 0.0;

        // When: The configuration validates the nonnegative domains
        OptimizerConfiguration configuration = Configuration(
            betaOne: PositiveZero,
            betaTwo: PositiveZero,
            weightDecay: PositiveZero
        );

        // Then: Every admitted zero retains exact positive-zero bits
        Assert.Equal(0, BitConverter.SingleToInt32Bits(configuration.BetaOne));
        Assert.Equal(0, BitConverter.SingleToInt32Bits(configuration.BetaTwo));
        Assert.Equal(0, BitConverter.SingleToInt32Bits(configuration.WeightDecay));
    }

    /// <summary>Verifies forged optimizer enum members are refused.</summary>
    [Fact]
    public void ShouldRejectValueWhenOptimizerVariantIsUnregistered()
    {
        // Given: An enum value outside the two mandatory variants
        OptimizerVariant forged = (OptimizerVariant)int.MaxValue;

        // When: The configuration validates the closed variant registry
        OptimizerConfigurationException error = Assert.Throws<OptimizerConfigurationException>(() =>
            Configuration(optimizerVariant: forged)
        );

        // Then: The forged member is rejected at the variant boundary
        Assert.Equal("variant", error.ParamName);
    }

    /// <summary>Verifies every numeric domain rejects invalid materialized binary32.</summary>
    /// <param name="field">The field receiving the invalid value.</param>
    /// <param name="value">The binary64 input to materialize.</param>
    [Theory]
    [InlineData("learningRate", 0.0, Label = "zero-learning-rate")]
    [InlineData("learningRate", double.PositiveInfinity, Label = "infinite-learning-rate")]
    [InlineData("learningRate", double.MaxValue, Label = "overflowing-learning-rate")]
    [InlineData("betaOne", 1.0, Label = "beta-one-upper-bound")]
    [InlineData("betaOne", -0.0, Label = "beta-one-negative-zero")]
    [InlineData("betaTwo", -1.0, Label = "beta-two-negative")]
    [InlineData("betaTwo", double.NaN, Label = "beta-two-not-a-number")]
    [InlineData("optimizerEpsilon", 0.0, Label = "zero-optimizer-epsilon")]
    [InlineData("optimizerEpsilon", double.NegativeInfinity, Label = "infinite-epsilon")]
    [InlineData("weightDecay", -0.0, Label = "weight-decay-negative-zero")]
    [InlineData("weightDecay", -1.0E-50, Label = "weight-decay-rounds-negative-zero")]
    [InlineData("weightDecay", -1.0, Label = "negative-weight-decay")]
    public void ShouldRejectValueWhenNumericFieldLeavesDomain(string field, double value)
    {
        // Given: A complete configuration with exactly one invalid numeric source value
        double learningRate = field == "learningRate" ? value : 0.01;
        double betaOne = field == "betaOne" ? value : 0.9;
        double betaTwo = field == "betaTwo" ? value : 0.99;
        double optimizerEpsilon = field == "optimizerEpsilon" ? value : 1.0E-8;
        double weightDecay = field == "weightDecay" ? value : 0.1;

        // When: The configuration materializes the source values to binary32
        OptimizerConfigurationException error = Assert.Throws<OptimizerConfigurationException>(() =>
            Configuration(
                learningRate: learningRate,
                betaOne: betaOne,
                betaTwo: betaTwo,
                optimizerEpsilon: optimizerEpsilon,
                weightDecay: weightDecay
            )
        );

        // Then: It rejects the named field without clamping or substituting a default
        Assert.Equal(field, error.ParamName);
    }

    /// <summary>Verifies a source value that rounds to the unit bound is refused.</summary>
    [Fact]
    public void ShouldRejectValueWhenBetaRoundsToOne()
    {
        // Given: The binary64 predecessor of one, which rounds to binary32 one
        double betaOne = Math.BitDecrement(1.0);

        // When: The beta is materialized before range validation
        OptimizerConfigurationException error = Assert.Throws<OptimizerConfigurationException>(() =>
            Configuration(betaOne: betaOne)
        );

        // Then: The rounded upper-bound value is refused
        Assert.Equal("betaOne", error.ParamName);
    }

    /// <summary>Verifies multiplicative decay cannot remove an entire parameter in one step.</summary>
    /// <param name="learningRateBits">The exact binary32 learning-rate bits.</param>
    /// <param name="weightDecayBits">The exact binary32 weight-decay bits.</param>
    [Theory]
    [InlineData(0x3F800000, 0x3F800000, Label = "exact-unit-product")]
    [InlineData(0x3F800001, 0x3F7FFFFE, Label = "product-rounds-to-unit")]
    public void ShouldRejectValuesWhenDecayFractionReachesOne(int learningRateBits, int weightDecayBits)
    {
        // Given: Individually valid values whose binary32 product reaches one
        double learningRate = BitConverter.Int32BitsToSingle(learningRateBits);
        double weightDecay = BitConverter.Int32BitsToSingle(weightDecayBits);

        // When: The configuration validates the materialized decay fraction
        OptimizerConfigurationException error = Assert.Throws<OptimizerConfigurationException>(() =>
            Configuration(learningRate: learningRate, weightDecay: weightDecay)
        );

        // Then: The coupled field relationship is rejected
        Assert.Equal("weightDecay", error.ParamName);
    }

    /// <summary>Verifies the mandatory empty variant payload cannot be omitted.</summary>
    [Fact]
    public void ShouldRejectValueWhenVariantPayloadIsNull()
    {
        // Given: A missing variant-specific closed record
        OptimizerVariantPayload? payload = null;

        // When: The complete optimizer configuration is constructed
        OptimizerConfigurationException error = Assert.Throws<OptimizerConfigurationException>(() =>
            new OptimizerConfiguration(
                OptimizerVariant.AdamW32,
                learningRate: 0.01,
                betaOne: 0.9,
                betaTwo: 0.99,
                optimizerEpsilon: 1.0E-8,
                weightDecay: 0.1,
                payload!
            )
        );

        // Then: The missing required payload is rejected
        Assert.Equal("variantPayload", error.ParamName);
    }

    private static OptimizerConfiguration Configuration(
        OptimizerVariant optimizerVariant = OptimizerVariant.AdamW32,
        double learningRate = 0.01,
        double betaOne = 0.9,
        double betaTwo = 0.99,
        double optimizerEpsilon = 1.0E-8,
        double weightDecay = 0.1,
        OptimizerVariantPayload? variantPayload = null
    )
    {
        return new OptimizerConfiguration(
            optimizerVariant,
            learningRate,
            betaOne,
            betaTwo,
            optimizerEpsilon,
            weightDecay,
            variantPayload ?? new OptimizerVariantPayload()
        );
    }
}
