using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using static Kamerton.Diagnostics.CompletedReset.CompletedResetValidationPrimitives;

namespace Kamerton.Diagnostics.CompletedReset;

/// <summary>
/// The checks of a completed reset's event that do not depend on the engine: its plan and generation bindings, and its
/// selected slices against the advisory plan. The engine adds its own ledger-advance and cohort checks.
/// </summary>
internal static class CompletedResetEventBindings
{
    /// <summary>
    /// Checks the event's scalar bindings and slices and returns the plan's selected coordinates in plan order.
    /// </summary>
    internal static NeuronCoordinate[] RequireSelectionBindings<TDescriptor>(
        CompletedResetValidationContext<TDescriptor> context
    )
        where TDescriptor : IGraphParameterMetadata
    {
        RequireScalarBindings(context);
        return RequireSelections(context);
    }

    private static void RequireScalarBindings<TDescriptor>(CompletedResetValidationContext<TDescriptor> context)
        where TDescriptor : IGraphParameterMetadata
    {
        CompletedResetEventSnapshot resetEvent = context.ResetEvent;
        RequirePlanBindings(context, resetEvent);
        RequireGenerationBindings(context, resetEvent);
    }

    private static void RequirePlanBindings<TDescriptor>(
        CompletedResetValidationContext<TDescriptor> context,
        CompletedResetEventSnapshot resetEvent
    )
        where TDescriptor : IGraphParameterMetadata
    {
        OptimizerConfiguration optimizer = context.Configuration.OptimizerConfiguration
            ?? throw Failure(
                CompletedResetValidationRule.InputAuthentication,
                "Completed reset requires an optimizer configuration."
            );
        string expectedVariant = OptimizerVariantContract.GetId(optimizer.OptimizerVariant);
        CompletedResetEventStructuralAuthentication.RequireActionIdentity(
            resetEvent.ActionIdentitySha256,
            context.ExpectedActionIdentitySha256
        );
        CompletedResetEventStructuralAuthentication.RequirePlanBindings(
            resetEvent.SelectedSlices.Count,
            context.ResetPlan.Selections.Count,
            resetEvent.PolicyIdentitySha256,
            context.ResetPlan.PolicyIdentitySha256,
            resetEvent.ParameterSeed,
            context.Before.ParameterSeed,
            context.ResetPlan.ConfigurationSha256,
            context.Configuration.ConfigurationSha256,
            resetEvent.OptimizerVariantId,
            expectedVariant,
            context.Before.OptimizerVariantId,
            context.After.OptimizerVariantId
        );
    }

    private static void RequireGenerationBindings<TDescriptor>(
        CompletedResetValidationContext<TDescriptor> context,
        CompletedResetEventSnapshot resetEvent
    )
        where TDescriptor : IGraphParameterMetadata
    {
        CompletedResetEventStructuralAuthentication.RequireGenerationBindings(
            resetEvent.PreParameterGenerationId,
            resetEvent.PostParameterGenerationId,
            context.Before.ParameterGenerationId,
            context.After.ParameterGenerationId,
            resetEvent.PreLedgerSha256,
            resetEvent.PostLedgerSha256,
            context.Before.Ledger.PayloadSha256,
            context.After.Ledger.PayloadSha256,
            resetEvent.InitializationIdentitySha256,
            context.Before.Ledger.InitializationIdentitySha256,
            context.After.Ledger.InitializationIdentitySha256
        );
    }

    private static NeuronCoordinate[] RequireSelections<TDescriptor>(
        CompletedResetValidationContext<TDescriptor> context
    )
        where TDescriptor : IGraphParameterMetadata
    {
        ModelConfiguration configuration = context.Configuration.ModelConfiguration;
        NeuronCoordinate[] coordinates = new NeuronCoordinate[context.ResetPlan.Selections.Count];
        for (int index = 0; index < coordinates.Length; index++)
        {
            NeuronCoordinate coordinate = context.ResetPlan.Selections[index];
            CompletedResetEventSliceSnapshot slice = context.ResetEvent.SelectedSlices[index];
            coordinates[index] = coordinate;
            RequireCoordinate(configuration, coordinate, slice);
            RequireSliceDigests(slice);
        }

        return coordinates;
    }

    private static void RequireCoordinate(
        ModelConfiguration configuration,
        NeuronCoordinate coordinate,
        CompletedResetEventSliceSnapshot slice
    )
    {
        if (
            slice.BlockNumber != coordinate.BlockNumber
            || slice.IntermediateIndex != coordinate.IntermediateIndex
            || slice.BlockNumber < 0
            || slice.BlockNumber >= configuration.BlockCount
            || slice.IntermediateIndex < 0
            || slice.IntermediateIndex >= configuration.IntermediateWidth
            || slice.ResetGeneration is < 1 or > MaximumResetGeneration
        )
        {
            throw Failure(
                CompletedResetValidationRule.EventSliceInventory,
                "Reset event slice inventory disagrees with the advisory plan."
            );
        }
    }

    private static void RequireSliceDigests(CompletedResetEventSliceSnapshot slice)
    {
        CompletedResetEventStructuralAuthentication.RequireSliceDigests(
            slice.UpProjectionRowSha256,
            slice.GateProjectionRowSha256,
            slice.DownProjectionColumnSha256
        );
    }
}
