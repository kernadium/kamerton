using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Engine.ScalarSemantics;
using Kamerton.RandomNumberGeneration;

namespace Kamerton.Educational.Runner.Strict;

/// <summary>
/// Captures one executed strict-scalar assessment for both provider admission and future
/// capability reporting, preventing advertisement/use predicate drift.
/// </summary>
internal sealed class StrictNormalMathProviderAdmission
{
    private readonly StrictScalarCapabilityBinding capabilityBinding;

    private StrictNormalMathProviderAdmission(StrictScalarSemanticsAssessment assessment)
    {
        capabilityBinding = new StrictScalarCapabilityBinding(assessment);
    }

    internal StrictScalarSemanticsAssessment Assessment => capabilityBinding.Assessment;

    internal string AssessmentIdentity => capabilityBinding.AssessmentIdentity;

    internal CapabilityPredicateRegistration PredicateRegistration => capabilityBinding.PredicateRegistration;

    internal bool PredicateValue => capabilityBinding.PredicateValue;

    internal CapabilityRefusal? Refusal => capabilityBinding.Refusal;

    internal static StrictNormalMathProviderAdmission AssessExecutionEnvironment()
    {
        return new StrictNormalMathProviderAdmission(StrictScalarSemantics.EvaluateProduction());
    }

    internal static StrictNormalMathProviderAdmission FromAssessmentForComposition(
        StrictScalarSemanticsAssessment assessment
    )
    {
        return new StrictNormalMathProviderAdmission(assessment);
    }

    internal INormalMath AdmitProvider()
    {
        return Assessment.IsSupported
            ? CorrectlyRoundedBinary32NormalMath.Create(Assessment.BatteryRevision)
            : throw new StrictScalarSemanticsNotSupportedException(Assessment);
    }

    internal ParameterRegistry InitializeParameters(
        ModelConfiguration modelConfiguration,
        AuthenticatedInitializationInput initializationInput
    )
    {
        return ParameterInitializer.Initialize(modelConfiguration, initializationInput, AdmitProvider());
    }
}
