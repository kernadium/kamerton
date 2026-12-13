using System;
using System.Linq;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Engine.ScalarSemantics;
using Kamerton.Educational.Runner.Strict;
using Kamerton.RandomNumberGeneration;
using Xunit;

namespace Kamerton.Educational.Tests.ScalarSemantics;

/// <summary>Verifies assess-once admission for strict scalar semantics.</summary>
public sealed class StrictScalarSemanticsTests
{
    /// <summary>Proves the complete passing battery admits the identified provider.</summary>
    [Fact]
    public void ShouldAdmitIdentifiedProviderWhenEveryWitnessMatches()
    {
        // Given: Test operations that match every strict scalar witness
        StrictScalarSemanticsTestOperations operations = new();

        // When: The battery is evaluated and its provider is admitted
        StrictScalarSemanticsAssessment assessment = StrictScalarSemantics.Evaluate(operations);
        StrictNormalMathProviderAdmission admission = StrictNormalMathProviderAdmission.FromAssessmentForComposition(
            assessment
        );
        INormalMath provider = admission.AdmitProvider();

        // Then: Complete identified evidence admits the strict normal-math provider
        Assert.True(assessment.IsSupported);
        Assert.Equal(StrictScalarSemantics.BatteryRevision, assessment.BatteryRevision);
        Assert.False(string.IsNullOrWhiteSpace(assessment.ExecutedRuntimeIdentity));
        Assert.Equal(StrictScalarSemantics.WitnessCount, assessment.WitnessResults.Length);
        Assert.Equal(
            "canonical-reference/tests/fixtures/strict_math/strict-math-kats.json",
            assessment.FixtureIdentity.SourcePath
        );
        Assert.Equal(StrictMathKatFixture.Identity, assessment.FixtureIdentity);
        Assert.Equal("kamerton.strict-math-kats.v1", assessment.FixtureIdentity.SchemaVersion);
        Assert.All(assessment.WitnessResults.ToArray(), result => Assert.True(result.Passed));
        Assert.Same(assessment, admission.Assessment);
        Assert.True(admission.PredicateValue);
        Assert.Same(CapabilityRegistry.DotNetEducationalStrictScalarSemantics, admission.PredicateRegistration);
        Assert.Null(admission.Refusal);
        Assert.Matches("^[0-9a-f]{64}$", admission.AssessmentIdentity);
        Assert.Equal(
            "core_math_logf_269440ffe229e3f825cb029f1ba89c8cdd7244da_"
                + "92c878fb172d9125fb6a20e04fb2fa84f03bc4decb4f483d74bc6d13dae26067_"
                + "dotnet_core_math_logf_port_v1_strict_scalar_semantics_battery_v1",
            provider.Identity
        );
    }

    /// <summary>Proves every individual witness is load-bearing for provider admission.</summary>
    [Theory]
    [InlineData((int)StrictScalarWitnessId.Binary64OperationStore, Label = "binary64-operation-store")]
    [InlineData((int)StrictScalarWitnessId.Binary32OperationStore, Label = "binary32-operation-store")]
    [InlineData((int)StrictScalarWitnessId.PlainMultiplyAddBinary64, Label = "plain-multiply-add-binary64")]
    [InlineData(
        (int)StrictScalarWitnessId.ExplicitFusedMultiplyAddBinary64,
        Label = "explicit-fused-multiply-add-binary64"
    )]
    [InlineData((int)StrictScalarWitnessId.PlainSquareSumBinary32, Label = "plain-square-sum-binary32")]
    [InlineData(
        (int)StrictScalarWitnessId.ExplicitFusedSquareSumBinary32,
        Label = "explicit-fused-square-sum-binary32"
    )]
    [InlineData((int)StrictScalarWitnessId.RoundToNearestEvenLower, Label = "rne-lower-tie")]
    [InlineData((int)StrictScalarWitnessId.RoundToNearestEvenUpper, Label = "rne-upper-tie")]
    [InlineData((int)StrictScalarWitnessId.DivideOneThird, Label = "divide-one-third")]
    [InlineData((int)StrictScalarWitnessId.DivideMinimumSubnormalTieToZero, Label = "divide-subnormal-tie-zero")]
    [InlineData((int)StrictScalarWitnessId.DivideMinimumSubnormalTieToEven, Label = "divide-subnormal-tie-even")]
    [InlineData((int)StrictScalarWitnessId.SquareRootMinimumSubnormal, Label = "sqrt-min-subnormal")]
    [InlineData((int)StrictScalarWitnessId.SquareRootBelowOne, Label = "sqrt-below-one")]
    [InlineData((int)StrictScalarWitnessId.LogMinimumSubnormal, Label = "log-min-subnormal")]
    [InlineData((int)StrictScalarWitnessId.LogMaximumSubnormal, Label = "log-max-subnormal")]
    [InlineData((int)StrictScalarWitnessId.LogMinimumNormal, Label = "log-min-normal")]
    [InlineData((int)StrictScalarWitnessId.LogMinimumNormalSuccessor, Label = "log-min-normal-successor")]
    [InlineData((int)StrictScalarWitnessId.LogOneHalf, Label = "log-one-half")]
    [InlineData((int)StrictScalarWitnessId.LogInverseSquareRootTwo, Label = "log-inverse-sqrt-two")]
    [InlineData((int)StrictScalarWitnessId.LogOnePredecessor, Label = "log-one-predecessor")]
    [InlineData((int)StrictScalarWitnessId.LogOne, Label = "log-one")]
    [InlineData((int)StrictScalarWitnessId.LogOneSuccessor, Label = "log-one-successor")]
    [InlineData((int)StrictScalarWitnessId.LogTwo, Label = "log-two")]
    [InlineData((int)StrictScalarWitnessId.LogTenSuccessor, Label = "log-ten-successor")]
    [InlineData((int)StrictScalarWitnessId.LogMaximumFinite, Label = "log-max-finite")]
    public void ShouldRefuseProviderWhenAnyWitnessDiffers(int failedWitnessValue)
    {
        // Given: Test operations that fail exactly one strict scalar witness
        StrictScalarWitnessId failedWitness = (StrictScalarWitnessId)failedWitnessValue;
        StrictScalarSemanticsTestOperations operations = new(failedWitness);

        // When: The assessment is composed into a provider admission
        StrictScalarSemanticsAssessment assessment = StrictScalarSemantics.Evaluate(operations);
        StrictNormalMathProviderAdmission admission = StrictNormalMathProviderAdmission.FromAssessmentForComposition(
            assessment
        );
        StrictScalarSemanticsNotSupportedException error = Assert.Throws<StrictScalarSemanticsNotSupportedException>(
            admission.AdmitProvider
        );

        // Then: Admission refuses with evidence linked to the failed witness
        Assert.False(assessment.IsSupported);
        StrictScalarWitnessResult failedResult = Assert.Single(assessment.WitnessResults.ToArray(), result =>
            !result.Passed
        );
        Assert.Equal(failedWitness, failedResult.WitnessId);
        Assert.Same(assessment, admission.Assessment);
        Assert.Same(assessment, error.Assessment);
        Assert.False(admission.PredicateValue);
        CapabilityRefusal refusal = Assert.IsType<CapabilityRefusal>(admission.Refusal);
        Assert.Equal("strict_scalar_semantics_not_supported", refusal.ReasonCode);
        Assert.Equal(
            "dotnet_educational.cpu_scalar.project_owned_scalar." + "execution_environment_strict_scalar_semantics",
            refusal.CapabilityPredicateId
        );
        Assert.False(refusal.PredicateValue);
        Assert.Equal("The execution environment failed the strict scalar-semantics witness battery.", error.Message);
        Assert.Matches("^[0-9a-f]{64}$", admission.AssessmentIdentity);
    }

    /// <summary>Proves the assessment owns its results and records the executed battery once.</summary>
    [Fact]
    public void ShouldRemainImmutableWhenSourceResultsAreChangedAfterConstruction()
    {
        // Given: An assessment constructed from a caller-owned result array
        StrictScalarSemanticsAssessment source = StrictScalarSemantics.Evaluate(
            new StrictScalarSemanticsTestOperations()
        );
        StrictScalarWitnessResult[] results = source.WitnessResults.ToArray();
        StrictScalarSemanticsAssessment assessment = new(
            results,
            StrictScalarSemantics.BatteryRevision,
            "test-runtime",
            source.FixtureIdentity
        );

        // When: The caller changes a source result after construction
        results[0] = results[0] with { ObservedBits = 1UL };

        // Then: Assessment evidence and identity remain immutable
        Assert.True(assessment.IsSupported);
        Assert.Equal(0UL, assessment.WitnessResults[0].ObservedBits);
        Assert.Equal("test-runtime", assessment.ExecutedRuntimeIdentity);
    }

    /// <summary>Executes the production battery without presuming support on an unknown runtime.</summary>
    [Fact]
    public void ShouldCaptureCompleteEvidenceWhenProductionEnvironmentIsAssessed()
    {
        // Given: The declared order of every strict scalar witness
        StrictScalarWitnessId[] expectedOrder = Enum.GetValues<StrictScalarWitnessId>();

        // When: The production runtime executes the complete battery
        StrictScalarSemanticsAssessment assessment = StrictScalarSemantics.EvaluateProduction();

        // Then: Evidence records the revision, runtime, and every witness in order
        Assert.Equal(StrictScalarSemantics.BatteryRevision, assessment.BatteryRevision);
        Assert.False(string.IsNullOrWhiteSpace(assessment.ExecutedRuntimeIdentity));
        Assert.Equal(expectedOrder, assessment.WitnessResults.ToArray().Select(result => result.WitnessId));
    }

    /// <summary>Proves the registered runtime-query row is literal, unique, and route-bound.</summary>
    [Fact]
    public void ShouldExposeExactTypedRegistrationWhenCapabilityRegistryIsRead()
    {
        // Given: The named provider-wide strict-scalar predicate row
        CapabilityPredicateRegistration registration = CapabilityRegistry.DotNetEducationalStrictScalarSemantics;

        // When: The named strict-scalar registration is retrieved
        CapabilityPredicateRegistration namedRegistration = CapabilityRegistry.DotNetEducationalStrictScalarSemantics;

        // Then: It is the exact registered runtime-query row for the provider route
        Assert.Same(registration, namedRegistration);
        Assert.Contains(registration, CapabilityRegistry.PredicateRegistrations);
        Assert.Equal("execution_environment_strict_scalar_semantics", registration.Kind);
        Assert.Equal(
            "dotnet_educational.cpu_scalar.project_owned_scalar." + "execution_environment_strict_scalar_semantics",
            registration.PredicateId
        );
        Assert.Equal("runtime_query", registration.EvaluationClassification);
        Assert.Equal("dotnet_educational.cpu_scalar.project_owned_scalar", registration.ProviderRouteId);
        Assert.Equal("strict_scalar_semantics_not_supported", registration.UnsupportedReasonCode);
        Assert.Equal(registration.ProviderRouteId + "." + registration.Kind, registration.PredicateId);
    }

    /// <summary>Proves assessment identity binds runtime and observed witness evidence.</summary>
    [Fact]
    public void ShouldChangeAssessmentIdentityWhenBoundEvidenceChanges()
    {
        // Given: A supported assessment and one altered witness result
        StrictScalarSemanticsAssessment source = StrictScalarSemantics.Evaluate(
            new StrictScalarSemanticsTestOperations()
        );
        StrictScalarWitnessResult[] changedResults = source.WitnessResults.ToArray();
        changedResults[0] = changedResults[0] with { ObservedBits = 1UL };

        // When: New capability bindings capture a changed runtime or changed witness
        StrictScalarSemanticsAssessment changedRuntime = new(
            source.WitnessResults.ToArray(),
            StrictScalarSemantics.BatteryRevision,
            "different-runtime",
            source.FixtureIdentity
        );
        StrictScalarSemanticsAssessment changedWitness = new(
            changedResults,
            StrictScalarSemantics.BatteryRevision,
            source.ExecutedRuntimeIdentity,
            source.FixtureIdentity
        );
        StrictNormalMathProviderAdmission sourceBinding =
            StrictNormalMathProviderAdmission.FromAssessmentForComposition(source);
        StrictNormalMathProviderAdmission runtimeBinding =
            StrictNormalMathProviderAdmission.FromAssessmentForComposition(changedRuntime);
        StrictNormalMathProviderAdmission witnessBinding =
            StrictNormalMathProviderAdmission.FromAssessmentForComposition(changedWitness);

        // Then: Each distinct evidence set receives a distinct assessment identity
        Assert.NotEqual(sourceBinding.AssessmentIdentity, runtimeBinding.AssessmentIdentity);
        Assert.NotEqual(sourceBinding.AssessmentIdentity, witnessBinding.AssessmentIdentity);
        Assert.NotEqual(runtimeBinding.AssessmentIdentity, witnessBinding.AssessmentIdentity);
    }
}
