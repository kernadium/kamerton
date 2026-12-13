using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics.CompletedReset;

namespace Kamerton.Diagnostics.CompletedResetPostconditions;

/// <summary>Checks reset weights, moments, q8 encoding, cohorts, event, and untouched state.</summary>
internal static class CompletedResetValidationOperation
{
    internal static CompletedResetValidation ValidateCompletedReset(CompletedResetValidationRequest request)
    {
        return CompletedResetValidationFlow.Guard(() => ValidateCore(request));
    }

    private static CompletedResetValidation ValidateCore(CompletedResetValidationRequest request)
    {
        CompletedResetValidationFlow.RequirePresent(request);
        ParameterShapePlan parameterPlan = ParameterShapePlan.Create(request.Configuration.ModelConfiguration);
        CompletedResetValidationContext context = CreateContext(request);
        CompletedResetSnapshotAuthentication.RequireInventory(
            context.Configuration,
            parameterPlan,
            context.Before,
            "pre-reset"
        );
        CompletedResetSnapshotAuthentication.RequireInventory(
            context.Configuration,
            parameterPlan,
            context.After,
            "post-reset"
        );
        return ValidateAuthenticatedSnapshots(context, parameterPlan);
    }

    /// <summary>Captures both snapshots and binds them, with the request's other evidence, into one context.</summary>
    internal static CompletedResetValidationContext CreateContext(CompletedResetValidationRequest request)
    {
        CapturedCompletedReset captured = CompletedResetValidationFlow.Capture(request.Before, request.After);
        return new CompletedResetValidationContext(
            request.Configuration,
            request.ResetPlan,
            captured.Before,
            captured.After,
            captured.ResetEvent,
            request.ExpectedActionIdentitySha256,
            request.MaterialReplay,
            request.Q8Replay
        );
    }

    /// <summary>Runs every check that follows the authentication of the pre-reset and post-reset snapshots.</summary>
    internal static CompletedResetValidation ValidateAuthenticatedSnapshots(
        CompletedResetValidationContext context,
        ParameterShapePlan parameterPlan
    )
    {
        CompletedResetEventAuthentication.RequireBindings(context);
        IReadOnlyList<CompletedResetMaterialSlice> authenticatedMaterial =
            CompletedResetMaterialAuthentication.Authenticate(
                context.Configuration.ConfigurationSha256,
                context.Before.ParameterGenerationId,
                context.ResetEvent,
                context.MaterialReplay,
                parameterPlan
            );
        CompletedResetParameterPostconditions.Require(context, parameterPlan, authenticatedMaterial);
        CompletedResetOptimizerPostconditions.Require(context, parameterPlan);
        CompletedResetCohortPostconditions.Require(context);

        return new CompletedResetValidation(
            context.Before.ParameterGenerationId,
            context.After.ParameterGenerationId,
            context.ResetEvent.PayloadSha256,
            context.ResetPlan.Selections.Count
        );
    }
}
