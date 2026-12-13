using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics.CompletedReset;
using static Kamerton.Diagnostics.CompletedReset.CompletedResetValidationPrimitives;

namespace Kamerton.Diagnostics.CompletedResetPostconditions;

/// <summary>
/// The shared snapshot authentication, with this engine's Muon momentum and cohort-product checks added.
/// </summary>
internal static class CompletedResetSnapshotAuthentication
{
    internal static void RequireInventory(
        IAdmittedConfiguration configuration,
        ParameterShapePlan parameterPlan,
        CompletedResetStateSnapshot snapshot,
        string role
    )
    {
        CompletedResetSnapshotChecks.RequireInventory(
            configuration,
            parameterPlan,
            snapshot,
            role,
            RequireEntry,
            RequireMuonProducts
        );
    }

    private static void RequireMuonProducts(IAdmittedConfiguration configuration, CompletedResetCohortSnapshot cohorts)
    {
        if (OptimizerVariantContract.IsMuon(configuration.OptimizerConfiguration!.OptimizerVariant))
        {
            MuonCompletedResetAuthentication.RequireProducts(configuration.ModelConfiguration, cohorts);
        }
    }

    private static void RequireEntry(
        ParameterShapeDescriptor expected,
        CompletedResetParameterSnapshot actual,
        string optimizerVariantId,
        string role
    )
    {
        CompletedResetSnapshotChecks.RequireParameter(expected, actual, role);
        if (
            OptimizerVariantContract.IsMuon(OptimizerVariantContract.ParseId(optimizerVariantId))
            && MuonBlockLayout.Owns(expected)
        )
        {
            MuonCompletedResetAuthentication.RequireMomentum(
                expected,
                actual.MuonMomentum,
                optimizerVariantId == "muon_hybrid_blockwise8bit",
                role
            );
            return;
        }

        if (actual.MuonMomentum is not null)
        {
            throw Failure(
                CompletedResetValidationRule.SnapshotPayload,
                "Unexpected Muon momentum in an AdamW-owned parameter."
            );
        }

        CompletedResetSnapshotChecks.RequireMoments(expected, actual, optimizerVariantId, role);
    }
}
