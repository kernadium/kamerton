using System;

namespace Kamerton.Contracts.V1.Configuration;

/// <summary>Closed mandatory OPT-STATE-001 optimizer variants.</summary>
public enum OptimizerVariant
{
    /// <summary>Full binary32 AdamW state.</summary>
    AdamW32,

    /// <summary>Blockwise q8 matrix moments with binary32 fallback state.</summary>
    HybridBlockwiseAdamW8Bit,

    /// <summary>Muon matrix momentum and an AdamW32 remainder.</summary>
    MuonHybrid32,

    /// <summary>Neuron-local linear q8 Muon momentum and an AdamW32 remainder.</summary>
    MuonHybridBlockwise8Bit,
}

/// <summary>Maps optimizer variants to their exact protected identifiers.</summary>
public static class OptimizerVariantContract
{
    /// <summary>Returns the protected identifier for a registered optimizer variant.</summary>
    public static string GetId(OptimizerVariant variant)
    {
        return variant switch
        {
            OptimizerVariant.AdamW32 => "adamw32",
            OptimizerVariant.HybridBlockwiseAdamW8Bit => "hybrid_blockwise_adamw8bit",
            OptimizerVariant.MuonHybrid32 => "muon_hybrid32",
            OptimizerVariant.MuonHybridBlockwise8Bit => "muon_hybrid_blockwise8bit",
            _ => throw new OptimizerConfigurationException(
                "optimizerVariant is outside the closed OPT-STATE-001 registry.",
                nameof(variant)
            ),
        };
    }

    /// <summary>Parses one exact protected optimizer-variant identifier.</summary>
    public static OptimizerVariant ParseId(string value)
    {
        return value switch
        {
            "adamw32" => OptimizerVariant.AdamW32,
            "hybrid_blockwise_adamw8bit" => OptimizerVariant.HybridBlockwiseAdamW8Bit,
            "muon_hybrid32" => OptimizerVariant.MuonHybrid32,
            "muon_hybrid_blockwise8bit" => OptimizerVariant.MuonHybridBlockwise8Bit,
            _ => throw new OptimizerConfigurationException(
                "optimizerVariant is outside the closed OPT-STATE-001 registry.",
                nameof(value)
            ),
        };
    }

    /// <summary>Whether the exact variant uses the Muon hybrid contract.</summary>
    public static bool IsMuon(OptimizerVariant variant)
    {
        _ = GetId(variant);
        return variant is OptimizerVariant.MuonHybrid32 or OptimizerVariant.MuonHybridBlockwise8Bit;
    }
}

/// <summary>Required empty closed variant-specific configuration record.</summary>
public sealed record class OptimizerVariantPayload { }

/// <summary>Immutable binary32 optimizer configuration with no implicit defaults.</summary>
public sealed record class OptimizerConfiguration
{
    /// <summary>Creates and validates an optimizer configuration.</summary>
    public OptimizerConfiguration(
        OptimizerVariant optimizerVariant,
        double learningRate,
        double betaOne,
        double betaTwo,
        double optimizerEpsilon,
        double weightDecay,
        OptimizerVariantPayload variantPayload,
        double? momentum = null
    )
    {
        _ = OptimizerVariantContract.GetId(optimizerVariant);
        if (variantPayload is null)
        {
            throw new OptimizerConfigurationException(
                "variantPayload must be the empty closed optimizer record.",
                nameof(variantPayload)
            );
        }

        float materializedLearningRate = Materialize(learningRate, nameof(learningRate), NumericDomain.Positive);
        float materializedBetaOne = Materialize(betaOne, nameof(betaOne), NumericDomain.UnitInterval);
        float materializedBetaTwo = Materialize(betaTwo, nameof(betaTwo), NumericDomain.UnitInterval);
        float materializedOptimizerEpsilon = Materialize(
            optimizerEpsilon,
            nameof(optimizerEpsilon),
            NumericDomain.Positive
        );
        float materializedWeightDecay = Materialize(weightDecay, nameof(weightDecay), NumericDomain.Nonnegative);
        ValidateDecayFraction(materializedLearningRate, materializedWeightDecay);
        if (OptimizerVariantContract.IsMuon(optimizerVariant) != momentum.HasValue)
        {
            throw InvalidValue(nameof(momentum), "is required for Muon and forbidden for AdamW");
        }

        Momentum = momentum.HasValue ? Materialize(momentum.Value, nameof(momentum), NumericDomain.UnitInterval) : null;

        OptimizerVariant = optimizerVariant;
        LearningRate = materializedLearningRate;
        BetaOne = materializedBetaOne;
        BetaTwo = materializedBetaTwo;
        OptimizerEpsilon = materializedOptimizerEpsilon;
        WeightDecay = materializedWeightDecay;
        VariantPayload = variantPayload;
    }

    /// <summary>Gets the closed optimizer variant.</summary>
    public OptimizerVariant OptimizerVariant { get; }

    /// <summary>Gets the binary32 learning rate.</summary>
    public float LearningRate { get; }

    /// <summary>Gets explicit Muon EMA momentum; absent for the unchanged AdamW wire branches.</summary>
    public float? Momentum { get; }

    /// <summary>Gets the binary32 first-moment decay coefficient.</summary>
    public float BetaOne { get; }

    /// <summary>Gets the binary32 second-moment decay coefficient.</summary>
    public float BetaTwo { get; }

    /// <summary>Gets the binary32 optimizer epsilon.</summary>
    public float OptimizerEpsilon { get; }

    /// <summary>Gets the binary32 weight-decay coefficient.</summary>
    public float WeightDecay { get; }

    /// <summary>Gets the mandatory empty variant payload.</summary>
    public OptimizerVariantPayload VariantPayload { get; }

    private static float Materialize(double value, string parameterName, NumericDomain domain)
    {
        float materialized = (float)value;
        if (!float.IsFinite(materialized))
        {
            throw InvalidValue(parameterName, "must materialize as finite binary32");
        }

        if (BitConverter.SingleToInt32Bits(materialized) == int.MinValue)
        {
            throw InvalidValue(parameterName, "must not materialize as negative zero");
        }

        bool valid = domain switch
        {
            NumericDomain.Positive => materialized > 0.0F,
            NumericDomain.UnitInterval => materialized is >= 0.0F and < 1.0F,
            NumericDomain.Nonnegative => materialized >= 0.0F,
            _ => false,
        };
        return valid ? materialized : throw InvalidValue(parameterName, DomainDescription(domain));
    }

    private static void ValidateDecayFraction(float learningRate, float weightDecay)
    {
        float decayFraction = (float)((double)learningRate * weightDecay);
        if (!float.IsFinite(decayFraction) || decayFraction >= 1.0F)
        {
            throw InvalidValue(
                nameof(weightDecay),
                "must make learningRate times weightDecay finite and less than one"
            );
        }
    }

    private static string DomainDescription(NumericDomain domain)
    {
        return domain switch
        {
            NumericDomain.Positive => "must be greater than positive zero after materialization",
            NumericDomain.UnitInterval => "must be in [0,1) after materialization",
            NumericDomain.Nonnegative => "must be nonnegative after materialization",
            _ => "has an unknown numeric domain",
        };
    }

    private static OptimizerConfigurationException InvalidValue(string parameterName, string requirement)
    {
        return new OptimizerConfigurationException($"{parameterName} {requirement}.", parameterName);
    }

    private enum NumericDomain
    {
        Positive,
        UnitInterval,
        Nonnegative,
    }
}

/// <summary>Raised when optimizer configuration leaves its protected domain.</summary>
/// <param name="message">Human-readable validation failure.</param>
/// <param name="parameterName">Offending parameter.</param>
public sealed class OptimizerConfigurationException(string message, string? parameterName)
    : ArgumentException(message, parameterName) { }
