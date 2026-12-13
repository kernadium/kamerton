using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Xunit;
using static Kamerton.Educational.Tests.CompletedReset.CompletedResetMutationPrimitives;
using static Kamerton.TestSupport.CompletedReset.CompletedResetTestMutations;

namespace Kamerton.Educational.Tests.CompletedReset;

/// <summary>Negative control proving post-snapshot authentication dominates later checks.</summary>
public sealed class CompletedResetSnapshotAuthenticationMutationTests
{
    /// <summary>Proves representation corruption becomes accepted when its dominating check is removed.</summary>
    [Fact]
    public void ShouldExposeInvalidRepresentationWhenPostSnapshotAuthenticationIsDisabled()
    {
        // Given: A post-reset snapshot whose moment representation is forged.
        CompletedResetValidationRequest request = MutatedRequest("snapshot_representation");

        // When: The real path runs, but the mutant omits only post-snapshot authentication.
        DiagnosticException guarded = Assert.Throws<DiagnosticException>(() =>
            CompletedResetValidationOperation.ValidateCompletedReset(request)
        );
        Exception? exposed = Record.Exception(() => ValidateWithPostSnapshotAuthenticationDisabled(request));

        // Then: The surviving guard owns the refusal; removing it admits the corruption.
        Assert.Equal(CompletedResetValidationRule.SnapshotRepresentation, guarded.CompletedResetRule);
        Assert.Null(exposed);
    }

    /// <summary>Proves a selected nonfinite value reaches a later rule when its guard is removed.</summary>
    [Fact]
    public void ShouldExposeNonfiniteSelectedParameterWhenPostSnapshotAuthenticationIsDisabled()
    {
        // Given: A post-reset snapshot with a NaN in one selected parameter slice.
        CompletedResetValidationRequest request = NonfiniteSelectedParameterRequest();

        // When: The real path runs, but the mutant omits only post-snapshot authentication.
        DiagnosticException guarded = Assert.Throws<DiagnosticException>(() =>
            CompletedResetValidationOperation.ValidateCompletedReset(request)
        );
        DiagnosticException exposed = Assert.Throws<DiagnosticException>(() =>
            ValidateWithPostSnapshotAuthenticationDisabled(request)
        );

        // Then: The earlier finite-domain guard prevents the invalid value reaching material replay.
        Assert.Equal(CompletedResetValidationRule.SnapshotFiniteDomain, guarded.CompletedResetRule);
        Assert.Equal(CompletedResetValidationRule.SelectedParameterMaterial, exposed.CompletedResetRule);
    }

    private static CompletedResetValidationRequest MutatedRequest(string mutation)
    {
        CompletedResetValidationRequest valid = CompletedResetMutationTestData.CreateRequest("valid");
        return CompletedResetValidationForgeryTestData.Mutate(valid, mutation);
    }

    private static CompletedResetValidationRequest NonfiniteSelectedParameterRequest()
    {
        CompletedResetValidationRequest valid = CompletedResetMutationTestData.CreateRequest("valid");
        CompletedResetStateSnapshot after = valid.After.CaptureAuthenticated();
        ParameterShapePlan plan = ParameterShapePlan.Create(valid.Configuration.ModelConfiguration);
        int parameterIndex = FindParameter(plan, GraphParameterRole.BlockUpProjectionWeight);
        CompletedResetParameterSnapshot parameter = after.Parameters[parameterIndex];
        int[] bits = Copy(parameter.Parameter.Bits);
        int intermediateIndex = valid.ResetPlan.Selections[0].IntermediateIndex;
        int width = checked((int)plan[parameterIndex].Shape[1]);
        int selectedIndex = checked(intermediateIndex * width);
        bits[selectedIndex] = unchecked((int)0x7fc00000);
        CompletedResetParameterSnapshot replacement = new(
            parameter.CanonicalName,
            Copy(parameter.Dimensions),
            Binary32(bits),
            parameter.FirstMoment,
            parameter.SecondMoment
        );
        Assert.False(float.IsFinite(BitConverter.Int32BitsToSingle(bits[selectedIndex])));
        return valid with
        {
            After = new FixedCompletedResetMutationSnapshotSource(ReplaceParameter(after, parameterIndex, replacement)),
        };
    }

    private static CompletedResetValidation ValidateWithPostSnapshotAuthenticationDisabled(
        CompletedResetValidationRequest request
    )
    {
        ParameterShapePlan parameterPlan = ParameterShapePlan.Create(request.Configuration.ModelConfiguration);
        CompletedResetValidationContext context = CompletedResetValidationOperation.CreateContext(request);
        CompletedResetSnapshotAuthentication.RequireInventory(
            request.Configuration,
            parameterPlan,
            context.Before,
            "pre-reset"
        );

        // Deliberate mutant: omit the one post-reset RequireInventory call.
        return CompletedResetValidationOperation.ValidateAuthenticatedSnapshots(context, parameterPlan);
    }
}
