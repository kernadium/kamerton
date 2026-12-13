using System;
using System.Linq;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Educational.Runner.CompletedReset;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.CompletedReset;
using Kamerton.TestSupport.CompletedReset;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Muon;

/// <summary>Real registered PRNG reset, exact momentum post-images and independent corruption controls.</summary>
public sealed class MuonResetTests
{
    /// <summary>Both variants retain the complete atomic reset and its real independent verifier.</summary>
    [Theory]
    [InlineData((int)OptimizerVariant.MuonHybrid32, Label = "muon32-reset")]
    [InlineData((int)OptimizerVariant.MuonHybridBlockwise8Bit, Label = "muon8-reset")]
    public void ShouldRejectChangedMomentumImageWhenARealMuonResetHasBeenVerified(int variant)
    {
        // Given: nonfresh state and one explicit neuron selected under an authenticated reset action.
        (AdmittedConfiguration configuration, EducationalTrainingState owner) = MuonTestContext.Training(
            (OptimizerVariant)variant
        );
        ParameterShapePlan plan = MuonTestContext.Plan();
        _ = owner.ApplyOptimizer(MuonTestContext.Gradients(owner.Snapshot.Parameters), MuonTestContext.Active(plan));
        EducationalTrainingSnapshot before = owner.Snapshot;
        NeuronCoordinate[] coordinates = [new(0, 1)];
        string action = new('a', 64);
        string policy = new('b', 64);
        DiagnosticResetPlan resetPlan = new(
            configuration.ConfigurationSha256,
            new string('c', 64),
            policy,
            coordinates
        );
        EducationalTrainingSnapshot after = owner.ResetNeurons(
            coordinates,
            action,
            policy,
            MuonTestContext.ResetProvider(configuration, before)
        );
        CompletedResetValidationRequest request = EducationalCompletedResetValidation.CreateRequest(
            configuration,
            resetPlan,
            action,
            before,
            after
        );
        // When: the real read-only completed-reset verifier accepts, then sees a reauthenticated wrong momentum image.
        CompletedResetValidation receipt = CompletedResetValidationOperation.ValidateCompletedReset(request);
        CompletedResetStateSnapshot captured = request.After.CaptureAuthenticated();
        int index = plan.BlockParameterIndex(0, GraphParameterRole.BlockUpProjectionWeight);
        CompletedResetParameterSnapshot original = captured.Parameters[index];
        CompletedResetMomentSnapshot changed = CorruptSelectedMomentum(
            original.MuonMomentum!,
            new MuonBlockLayout(plan[index])
        );
        CompletedResetParameterSnapshot[] entries = [.. captured.Parameters];
        entries[index] = new CompletedResetParameterSnapshot(
            original.CanonicalName,
            original.Dimensions.ToArray(),
            original.Parameter,
            changed
        );
        CompletedResetStateSnapshot forged = CompletedResetTestMutations.Replace(captured, parameters: entries);
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            CompletedResetValidationOperation.ValidateCompletedReset(
                request with
                {
                    After = new FixedCompletedResetMutationSnapshotSource(forged),
                }
            )
        );
        // Then: exact reset law fires while the real state, root count, event meanings and lineage stay intact.
        Assert.Equal(1, receipt.ValidatedSelectionCount);
        Assert.Equal(
            (OptimizerVariant)variant == OptimizerVariant.MuonHybrid32
                ? CompletedResetValidationRule.Binary32MomentImage
                : CompletedResetValidationRule.Q8MomentImage,
            error.CompletedResetRule
        );
        Assert.Equal(before.OptimizerState.CohortAges.UpdateCount, after.OptimizerState.CohortAges.UpdateCount);
        Assert.Equal(
            "muon_hybrid_cohort_products_freeze_reset_v1",
            after.LastResetEvent!.Versions.SpecVersions.GetProperty("optimizer_age").GetString()
        );
        Assert.Equal(1, Assert.Single(after.GenerationLedger.NeuronResetGenerationEntries).NeuronResetGeneration);
        Assert.Same(after, owner.Snapshot);
    }

    private static CompletedResetMomentSnapshot CorruptSelectedMomentum(
        CompletedResetMomentSnapshot original,
        MuonBlockLayout layout
    )
    {
        if (original.Binary32 is not null)
        {
            float[] values = [.. original.Binary32.Bits.Select(BitConverter.Int32BitsToSingle)];
            values[layout.Element(1, 0)] = 1.0F;
            return original with { Binary32 = EducationalCompletedResetSnapshotSource.CaptureBinary32(values) };
        }
        byte[] codes = [.. original.Codes!.Bytes];
        float[] scales = [.. original.Scales!.Bits.Select(BitConverter.Int32BitsToSingle)];
        codes[layout.Element(1, 0)] = 254;
        scales[layout.Scale(1, 0)] = 1.0F;
        return original with
        {
            Codes = EducationalCompletedResetSnapshotSource.CaptureBytes(codes),
            Scales = EducationalCompletedResetSnapshotSource.CaptureBinary32(scales),
        };
    }
}
