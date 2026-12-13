using System.Diagnostics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport;
using static Kamerton.DataTypes.Binary32Arithmetic;

namespace Kamerton.Educational.Optimizer.AdamW;

/// <summary>One admitted scalar weight, its gradient and its two current moments.</summary>
[DebuggerDisplay("master {MasterParameter}, gradient {Gradient}, first {FirstMoment}, second {SecondMoment}")]
internal readonly record struct AdamWElement(
    float MasterParameter,
    float Gradient,
    float FirstMoment,
    float SecondMoment
);

/// <summary>One storage-neutral AdamW element candidate.</summary>
[DebuggerDisplay("candidate master {MasterParameter}, first {FirstMoment}, second {SecondMoment}")]
internal readonly record struct AdamWElementUpdate(float MasterParameter, float FirstMoment, float SecondMoment);

/// <summary>Positive bias corrections for one active cohort, never for a frozen cohort.</summary>
internal readonly record struct BiasCorrection(float First, float Second);

/// <summary>Configured decay-first scalar law; each primitive retains its shared noncontracting RNE boundary.</summary>
[DebuggerDisplay("AdamW lr={configuration.LearningRate}, beta1={configuration.BetaOne}, beta2={configuration.BetaTwo}")]
internal sealed class AdamWUpdateLaw
{
    private readonly OptimizerConfiguration configuration;
    private readonly float oneMinusBetaOne;
    private readonly float oneMinusBetaTwo;
    private readonly float decayMultiplier;

    internal AdamWUpdateLaw(OptimizerConfiguration configuration)
    {
        this.configuration = configuration;
        // These admitted constants cannot fail. Their exact primitive operands/RNE boundaries are unchanged.
        oneMinusBetaOne = Subtract(1.0F, configuration.BetaOne, "one minus beta_one");
        oneMinusBetaTwo = Subtract(1.0F, configuration.BetaTwo, "one minus beta_two");
        float decayFraction = Multiply(configuration.LearningRate, configuration.WeightDecay, "decay fraction");
        decayMultiplier = Subtract(1.0F, decayFraction, "decay multiplier");
    }

    internal float DecayMultiplierFor(ParameterShapeDescriptor descriptor)
    {
        return OptimizerParameterSemantics.UsesWeightDecay(descriptor) ? decayMultiplier : 1.0F;
    }

    internal static BiasCorrection CorrectionFor(float nextFirstBetaProduct, float nextSecondBetaProduct)
    {
        OptimizerMomentStateAdmission.RequireAdvancedBetaProduct(nextFirstBetaProduct, "first-beta product");
        OptimizerMomentStateAdmission.RequireAdvancedBetaProduct(nextSecondBetaProduct, "second-beta product");
        float first = Subtract(1.0F, nextFirstBetaProduct, "first bias correction");
        float second = Subtract(1.0F, nextSecondBetaProduct, "second bias correction");
        if (first <= 0.0F || second <= 0.0F)
        {
            throw new OptimizerException("Active cohort bias corrections must be positive.");
        }
        return new BiasCorrection(first, second);
    }

    internal AdamWElementUpdate Update(AdamWElement element, BiasCorrection correction, float parameterDecayMultiplier)
    {
        // m' = beta1*m + (1-beta1)*g; v' = beta2*v + (1-beta2)*g*g.
        // Parameters/gradients/state were authenticated before this admitted scalar traversal.
        float firstDecay = Multiply(configuration.BetaOne, element.FirstMoment, "first moment decay");
        float firstInnovation = Multiply(oneMinusBetaOne, element.Gradient, "first moment innovation");
        float nextFirstMoment = Add(firstDecay, firstInnovation, "first moment");
        float gradientSquare = Multiply(element.Gradient, element.Gradient, "gradient square");
        float secondDecay = Multiply(configuration.BetaTwo, element.SecondMoment, "second moment decay");
        float secondInnovation = Multiply(oneMinusBetaTwo, gradientSquare, "second moment innovation");
        float nextSecondMoment = Add(secondDecay, secondInnovation, "second moment");

        // direction = (m'/(1-beta1_product)) / (sqrt(v'/(1-beta2_product)) + epsilon).
        float correctedFirst = Divide(nextFirstMoment, correction.First, "corrected first moment");
        float correctedSecond = Divide(nextSecondMoment, correction.Second, "corrected second moment");
        float secondMomentRoot = SquareRoot(correctedSecond, "second-moment root");
        float denominator = Add(secondMomentRoot, configuration.OptimizerEpsilon, "AdamW denominator");
        float adaptiveDirection = Divide(correctedFirst, denominator, "adaptive direction");

        // master' = master*(1-lr*decay) - lr*direction; output bias uses multiplier one.
        float decayedParameter = Multiply(element.MasterParameter, parameterDecayMultiplier, "decayed parameter");
        float adaptiveDelta = Multiply(configuration.LearningRate, adaptiveDirection, "adaptive delta");
        float nextMasterParameter = Subtract(decayedParameter, adaptiveDelta, "master parameter");
        return new AdamWElementUpdate(nextMasterParameter, nextFirstMoment, nextSecondMoment);
    }
}
