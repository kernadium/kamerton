using System;
using System.Collections.Generic;
using System.Reflection;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics.CompletedReset;
using Xunit;

namespace Kamerton.Educational.Tests.CompletedReset;

/// <summary>Adjacent mutations for every exact completed-reset postcondition family.</summary>
public sealed class CompletedResetPostconditionMutationTests
{
    /// <summary>Proves each neighboring invalid image is rejected for its stable typed rule.</summary>
    [Theory]
    [InlineData(
        "untouched_parameter",
        (int)CompletedResetValidationRule.UntouchedParameter,
        "diagnostics.completed_reset.untouched_parameter",
        Label = "untouched_parameter"
    )]
    [InlineData(
        "binary_selected_first",
        (int)CompletedResetValidationRule.Binary32MomentImage,
        "diagnostics.completed_reset.binary32_moment_image",
        Label = "binary_selected_first"
    )]
    [InlineData(
        "binary_selected_second",
        (int)CompletedResetValidationRule.Binary32MomentImage,
        "diagnostics.completed_reset.binary32_moment_image",
        Label = "binary_selected_second"
    )]
    [InlineData(
        "binary_untouched_first",
        (int)CompletedResetValidationRule.Binary32MomentImage,
        "diagnostics.completed_reset.binary32_moment_image",
        Label = "binary_untouched_first"
    )]
    [InlineData(
        "binary_untouched_second",
        (int)CompletedResetValidationRule.Binary32MomentImage,
        "diagnostics.completed_reset.binary32_moment_image",
        Label = "binary_untouched_second"
    )]
    [InlineData(
        "q8_selected_first_code",
        (int)CompletedResetValidationRule.Q8MomentImage,
        "diagnostics.completed_reset.q8_moment_image",
        Label = "q8_selected_first_code"
    )]
    [InlineData(
        "q8_selected_second_scale",
        (int)CompletedResetValidationRule.Q8MomentImage,
        "diagnostics.completed_reset.q8_moment_image",
        Label = "q8_selected_second_scale"
    )]
    [InlineData(
        "q8_untouched_first_code",
        (int)CompletedResetValidationRule.Q8MomentImage,
        "diagnostics.completed_reset.q8_moment_image",
        Label = "q8_untouched_first_code"
    )]
    [InlineData(
        "q8_untouched_second_scale",
        (int)CompletedResetValidationRule.Q8MomentImage,
        "diagnostics.completed_reset.q8_moment_image",
        Label = "q8_untouched_second_scale"
    )]
    [InlineData(
        "cohort_selected_first",
        (int)CompletedResetValidationRule.CohortValues,
        "diagnostics.completed_reset.cohort_values",
        Label = "cohort_selected_first"
    )]
    [InlineData(
        "cohort_selected_second",
        (int)CompletedResetValidationRule.CohortValues,
        "diagnostics.completed_reset.cohort_values",
        Label = "cohort_selected_second"
    )]
    [InlineData(
        "cohort_untouched_first",
        (int)CompletedResetValidationRule.CohortValues,
        "diagnostics.completed_reset.cohort_values",
        Label = "cohort_untouched_first"
    )]
    [InlineData(
        "cohort_untouched_second",
        (int)CompletedResetValidationRule.CohortValues,
        "diagnostics.completed_reset.cohort_values",
        Label = "cohort_untouched_second"
    )]
    [InlineData(
        "update_count",
        (int)CompletedResetValidationRule.CohortInventory,
        "diagnostics.completed_reset.cohort_inventory",
        Label = "update_count"
    )]
    [InlineData(
        "selected_parameter_material",
        (int)CompletedResetValidationRule.SelectedParameterMaterial,
        "diagnostics.completed_reset.selected_parameter_material",
        Label = "selected_parameter_material"
    )]
    [InlineData(
        "q8_replay",
        (int)CompletedResetValidationRule.Q8MomentReplay,
        "diagnostics.completed_reset.q8_moment_replay",
        Label = "q8_replay"
    )]
    [InlineData(
        "event_action_identity",
        (int)CompletedResetValidationRule.EventActionIdentity,
        "diagnostics.completed_reset.event_action_identity",
        Label = "event_action_identity"
    )]
    public void ShouldRefuseCompletedResetWhenAdjacentRuleInputIsMutated(
        string mutation,
        int expectedRuleValue,
        string expectedErrorId
    )
    {
        // Given: One admitted real reset with exactly one postcondition leaf mutated and rehashed.
        CompletedResetValidationRequest request = CompletedResetMutationTestData.CreateRequest(mutation);
        CompletedResetValidationRule expectedRule = (CompletedResetValidationRule)expectedRuleValue;

        // When: Exact validation reaches the postcondition checker behind schema admission.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            CompletedResetValidationOperation.ValidateCompletedReset(request)
        );

        // Then: The intended stable rule, rather than an earlier digest check, rejects the image.
        Assert.Equal(expectedRule, error.CompletedResetRule);
        Assert.Equal(expectedErrorId, error.ErrorId);
    }

    /// <summary>Proves actual firing data covers the complete declared stable rule set.</summary>
    [Fact]
    public void ShouldCoverEveryDeclaredCompletedResetRuleWhenFiringCasesAreCensused()
    {
        // Given: The exact case rows consumed by both full-operation mutation theories.
        HashSet<CompletedResetValidationRule> covered = [];
        AddCases(
            covered,
            typeof(CompletedResetPostconditionMutationTests),
            nameof(ShouldRefuseCompletedResetWhenAdjacentRuleInputIsMutated)
        );
        AddCases(
            covered,
            typeof(CompletedResetValidationForgeryTests),
            nameof(CompletedResetValidationForgeryTests.ShouldRefuseCompletedResetWhenAuthenticatedRuleInputIsMutated)
        );
        CompletedResetValidationRule[] declared = Enum.GetValues<CompletedResetValidationRule>();

        // When: Stable enum and literal ErrorId coverage are compared with the declaration.
        Assert.Equal(declared.Length, covered.Count);

        // Then: No declared rule is backed only by registry reflection rather than a firing case.
        Assert.All(declared, rule => Assert.Contains(rule, covered));
    }

    private static void AddCases(HashSet<CompletedResetValidationRule> covered, Type testType, string methodName)
    {
        MethodInfo method = testType.GetMethod(methodName)
            ?? throw new InvalidOperationException("Test method is absent from the rule census.");
        foreach (InlineDataAttribute row in method.GetCustomAttributes<InlineDataAttribute>())
        {
            object?[] data = row.Data;
            int ruleValue = Assert.IsType<int>(data[1]);
            string errorId = Assert.IsType<string>(data[2]);
            CompletedResetValidationRule rule = (CompletedResetValidationRule)ruleValue;
            Assert.Equal(CompletedResetValidationRuleContract.GetId(rule), errorId);
            covered.Add(rule);
        }
    }
}

internal sealed class MissingCompletedResetMaterialReplay : ICompletedResetMaterialReplay
{
    public IReadOnlyList<CompletedResetMaterialSlice> Replay(CompletedResetMaterialReplayRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return null!;
    }
}
