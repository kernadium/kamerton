using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.AdamW;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Optimizer.AdamW;

/// <summary>Verifies the storage-neutral OPT-STATE-001 AdamW law.</summary>
public sealed class AdamWUpdateLawTests
{
    /// <summary>Verifies the independent one-step vector bit for bit.</summary>
    [Fact]
    public void ShouldMatchEveryFrozenBitWhenAdamWAppliesTheOneStepVector()
    {
        // Given: Two output-weight elements and the independently frozen first-step products
        OptimizerConfiguration optimizer = Configuration();
        ParameterShapeDescriptor descriptor = OutputWeightDescriptor(outputBias: false);

        // When: The shared decay-first law updates both elements from fresh moment state
        AdamWElementUpdate positive = AdamWTestUpdate.Apply(
            optimizer,
            descriptor,
            new AdamWElement(1.0F, 0.5F, 0.0F, 0.0F),
            AdamWUpdateLaw.CorrectionFor(optimizer.BetaOne, optimizer.BetaTwo)
        );
        AdamWElementUpdate negative = AdamWTestUpdate.Apply(
            optimizer,
            descriptor,
            new AdamWElement(-2.0F, -0.25F, 0.0F, 0.0F),
            AdamWUpdateLaw.CorrectionFor(optimizer.BetaOne, optimizer.BetaTwo)
        );

        // Then: Parameters and logical moments equal every external KAT binary32 word
        Assert.Equal(0x3F7D2F1BU, Bits(positive.MasterParameter));
        Assert.Equal(0x3D4CCCD0U, Bits(positive.FirstMoment));
        Assert.Equal(0x39831200U, Bits(positive.SecondMoment));
        Assert.Equal(0xBFFE76C9U, Bits(negative.MasterParameter));
        Assert.Equal(0xBCCCCCD0U, Bits(negative.FirstMoment));
        Assert.Equal(0x38831200U, Bits(negative.SecondMoment));
    }

    /// <summary>Verifies nonfresh moments reproduce both scalar histories.</summary>
    /// <param name="isOutputBias">Whether the no-decay output-bias role is selected.</param>
    /// <param name="firstGradient">The first-step scalar gradient.</param>
    /// <param name="secondGradient">The second-step scalar gradient.</param>
    /// <param name="expectedParameterBits">The expected second-step parameter word.</param>
    /// <param name="expectedFirstMomentBits">The expected second-step first-moment word.</param>
    /// <param name="expectedSecondMomentBits">The expected second-step second-moment word.</param>
    [Theory]
    [InlineData(false, 0.5, -0.125, 0x3F7B_BAA0U, 0x3D05_1EBAU, 0x398B_2192U, Label = "matrix-with-decay")]
    [InlineData(true, -0.25, 0.75, 0x3F80_A5BEU, 0x3D57_0A41U, 0x3A23_D24EU, Label = "bias-without-decay")]
    public void ShouldMatchSecondStepBitsWhenAdamWAppliesProjectBHistory(
        bool isOutputBias,
        double firstGradient,
        double secondGradient,
        uint expectedParameterBits,
        uint expectedFirstMomentBits,
        uint expectedSecondMomentBits
    )
    {
        // Given: One output scalar and the independently frozen two-step gradient history
        OptimizerConfiguration optimizer = Configuration();
        ParameterShapePlan plan = ParameterShapePlan.Create(Model(outputBias: true));
        ParameterShapeDescriptor descriptor = isOutputBias ? plan[^1] : plan[^2];

        // When: The law advances through fresh state and then consumes the nonzero moments
        AdamWElementUpdate first = AdamWTestUpdate.Apply(
            optimizer,
            descriptor,
            new AdamWElement(1.0F, checked((float)firstGradient), 0.0F, 0.0F),
            AdamWUpdateLaw.CorrectionFor(optimizer.BetaOne, optimizer.BetaTwo)
        );
        AdamWElementUpdate second = AdamWTestUpdate.Apply(
            optimizer,
            descriptor,
            new AdamWElement(
                first.MasterParameter,
                checked((float)secondGradient),
                first.FirstMoment,
                first.SecondMoment
            ),
            AdamWUpdateLaw.CorrectionFor(
                BitConverter.UInt32BitsToSingle(0x3F4F_5C28U),
                BitConverter.UInt32BitsToSingle(0x3F7F_7CFFU)
            )
        );

        // Then: The complete second-step parameter and moments equal the external KAT words
        Assert.Equal(expectedParameterBits, Bits(second.MasterParameter));
        Assert.Equal(expectedFirstMomentBits, Bits(second.FirstMoment));
        Assert.Equal(expectedSecondMomentBits, Bits(second.SecondMoment));
    }

    /// <summary>Verifies the optional head bias never receives decoupled weight decay.</summary>
    [Fact]
    public void ShouldOmitDecayWhenParameterIsOutputProjectionBias()
    {
        // Given: Equal output-weight and output-bias scalars with a zero gradient
        OptimizerConfiguration optimizer = Configuration();
        ParameterShapePlan plan = ParameterShapePlan.Create(Model(outputBias: true));
        ParameterShapeDescriptor outputWeight = plan[^2];
        ParameterShapeDescriptor outputBias = plan[^1];

        // When: Both roles receive the same otherwise-zero AdamW update
        AdamWElementUpdate weight = AdamWTestUpdate.Apply(
            optimizer,
            outputWeight,
            new AdamWElement(1.0F, 0.0F, 0.0F, 0.0F),
            AdamWUpdateLaw.CorrectionFor(optimizer.BetaOne, optimizer.BetaTwo)
        );
        AdamWElementUpdate bias = AdamWTestUpdate.Apply(
            optimizer,
            outputBias,
            new AdamWElement(1.0F, 0.0F, 0.0F, 0.0F),
            AdamWUpdateLaw.CorrectionFor(optimizer.BetaOne, optimizer.BetaTwo)
        );

        // Then: Only the matrix follows the uniform every-matrix decay rule
        Assert.Equal(0x3F7FBE77U, Bits(weight.MasterParameter));
        Assert.Equal(0x3F800000U, Bits(bias.MasterParameter));
    }

    /// <summary>Verifies a nonfinite named intermediate refuses before a candidate is returned.</summary>
    [Fact]
    public void ShouldRejectUpdateWhenGradientSquareOverflows()
    {
        // Given: A finite gradient whose binary32 square is positive infinity
        OptimizerConfiguration optimizer = Configuration();
        ParameterShapeDescriptor descriptor = OutputWeightDescriptor(outputBias: false);

        // When: The storage-neutral law reaches the named gradient-square microsite
        NonFiniteException error = Assert.Throws<NonFiniteException>(() =>
            AdamWTestUpdate.Apply(
                optimizer,
                descriptor,
                new AdamWElement(1.0F, float.MaxValue, 0.0F, 0.0F),
                AdamWUpdateLaw.CorrectionFor(optimizer.BetaOne, optimizer.BetaTwo)
            )
        );

        // Then: It refuses the nonfinite intermediate rather than publishing partial values
        Assert.Contains("gradient square", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies active bias correction cannot consume an unadvanced cohort product.</summary>
    [Fact]
    public void ShouldRejectUpdateWhenActiveBetaProductIsOne()
    {
        // Given: A fresh, unadvanced first-beta product for an allegedly active cohort
        OptimizerConfiguration optimizer = Configuration();
        ParameterShapeDescriptor descriptor = OutputWeightDescriptor(outputBias: false);

        // When: The update law validates the products before performing arithmetic
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            AdamWTestUpdate.Apply(
                optimizer,
                descriptor,
                new AdamWElement(1.0F, 0.5F, 0.0F, 0.0F),
                AdamWUpdateLaw.CorrectionFor(1.0F, optimizer.BetaTwo)
            )
        );

        // Then: The impossible active age is refused at its exact boundary
        Assert.Contains("first-beta product", error.Message, StringComparison.Ordinal);
    }

    private static uint Bits(float value)
    {
        return unchecked((uint)BitConverter.SingleToInt32Bits(value));
    }

    private static OptimizerConfiguration Configuration()
    {
        return new OptimizerConfiguration(
            OptimizerVariant.AdamW32,
            learningRate: 0.01,
            betaOne: 0.9,
            betaTwo: 0.999,
            optimizerEpsilon: 1.0E-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );
    }

    private static ModelConfiguration Model(bool outputBias)
    {
        return new ModelConfiguration(
            inputWidth: 1,
            modelWidth: 2,
            intermediateWidth: 1,
            blockCount: 1,
            outputWidth: 1,
            outputBias,
            rmsEpsilon: 1.0E-6
        );
    }

    private static ParameterShapeDescriptor OutputWeightDescriptor(bool outputBias)
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(Model(outputBias));
        return plan[outputBias ? plan.Count - 2 : plan.Count - 1];
    }
}
