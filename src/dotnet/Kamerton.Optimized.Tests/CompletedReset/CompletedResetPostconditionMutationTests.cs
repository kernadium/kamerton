using Kamerton.Contracts.V1.Diagnostics;
using Xunit;

namespace Kamerton.Optimized.Tests.CompletedReset;

/// <summary>Adjacent self-hashed mutations for each completed-reset postcondition family.</summary>
public sealed class CompletedResetPostconditionMutationTests
{
    /// <summary>Proves eight ordinary-hash-valid leaves reach their semantic rule.</summary>
    [Theory]
    [InlineData(
        "unselected_parameter",
        (int)CompletedResetValidationRule.UntouchedParameter,
        Label = "unselected-parameter-bit"
    )]
    [InlineData(
        "selected_parameter",
        (int)CompletedResetValidationRule.SelectedParameterMaterial,
        Label = "selected-parameter-bit"
    )]
    [InlineData(
        "binary_selected_first",
        (int)CompletedResetValidationRule.Binary32MomentImage,
        Label = "selected-binary32-first-nonzero"
    )]
    [InlineData(
        "binary_unselected_second",
        (int)CompletedResetValidationRule.Binary32MomentImage,
        Label = "unselected-binary32-second-changed"
    )]
    [InlineData(
        "q8_selected_first_code",
        (int)CompletedResetValidationRule.Q8MomentImage,
        Label = "selected-q8-first-code-changed"
    )]
    [InlineData(
        "q8_unselected_second_scale",
        (int)CompletedResetValidationRule.Q8MomentImage,
        Label = "unselected-q8-second-scale-changed"
    )]
    [InlineData(
        "cohort_selected_first",
        (int)CompletedResetValidationRule.CohortValues,
        Label = "selected-first-cohort-not-one"
    )]
    [InlineData(
        "cohort_unselected_second",
        (int)CompletedResetValidationRule.CohortValues,
        Label = "unselected-second-cohort-changed"
    )]
    public void ShouldRefusePostconditionWhenOrdinaryPayloadHashIsRecomputed(string mutation, int expectedRuleValue)
    {
        // Given: One real reset with exactly one adjacent payload leaf changed and rehashed.
        CompletedResetValidationRequest request = CompletedResetPostconditionMutationData.CreateRequest(mutation);
        CompletedResetValidationRule expectedRule = (CompletedResetValidationRule)expectedRuleValue;

        // When: Snapshot admission accepts the ordinary payload digest and checks semantics.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            CompletedResetValidationOperation.ValidateCompletedReset(request)
        );

        // Then: The intended exact postcondition, rather than payload authentication, refuses it.
        Assert.Equal(expectedRule, error.CompletedResetRule);
    }
}
