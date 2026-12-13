using System;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Engine;
using Kamerton.RandomNumberGeneration;

namespace Kamerton.Optimized.Runner;

/// <summary>
/// Admits dotnet_optimized initialization from one dotnet_optimized-owned observation, or returns its registered
/// refusal.
/// </summary>
internal sealed class StrictNormalMathProviderAdmission(OptimizedStrictScalarAssessment assessment)
{
    internal OptimizedStrictScalarAssessment Assessment { get; } =
        assessment ?? throw new ArgumentNullException(nameof(assessment));

    internal bool PredicateValue => Assessment.IsSupported;

    internal CapabilityRefusal? Refusal =>
        PredicateValue
            ? null
            : new CapabilityRefusal(
                CapabilityRegistry.DotNetOptimizedStrictScalarSemantics.UnsupportedReasonCode,
                "The execution environment failed the strict scalar-semantics witness battery.",
                CapabilityRegistry.DotNetOptimizedStrictScalarSemantics.PredicateId,
                false
            );

    internal static StrictNormalMathProviderAdmission AssessExecutionEnvironment()
    {
        return new StrictNormalMathProviderAdmission(OptimizedStrictScalarAssessment.Evaluate());
    }

    internal INormalMath AdmitProvider()
    {
        return PredicateValue
            ? CorrectlyRoundedBinary32NormalMath.Create(OptimizedStrictScalarAssessment.BatteryRevision)
            : throw new StrictNormalMathProviderRefusedException(this);
    }
}

/// <summary>
/// Preserves the engine-owned failed predicate if provider admission refuses during a prepared operation.
/// </summary>
internal sealed class StrictNormalMathProviderRefusedException(StrictNormalMathProviderAdmission admission)
    : InvalidOperationException("dotnet_optimized cannot admit initialization math from failed scalar evidence.")
{
    internal CapabilityRefusal Refusal { get; } =
        admission.Refusal
        ?? throw new ArgumentException(
            "Provider refusal requires an actual failed dotnet_optimized assessment.",
            nameof(admission)
        );
}
