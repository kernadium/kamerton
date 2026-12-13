using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Runner.Diagnostic;
using Kamerton.Educational.Runner.Training;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Muon;

/// <summary>Real owner transactions separate diagnostic count, Muon storage custody and numeric recurrence.</summary>
public sealed class MuonCandidateControlsTests
{
    /// <summary>The diagnostic uint64 count never enters either optimizer's numerical age law.</summary>
    /// <param name="variant">Exact admitted Muon branch.</param>
    [Theory]
    [InlineData((int)OptimizerVariant.MuonHybrid32, Label = "muon32-count")]
    [InlineData((int)OptimizerVariant.MuonHybridBlockwise8Bit, Label = "muon8-count")]
    public void ShouldKeepMasterWordsIdenticalWhenOnlyDiagnosticUpdateCountChanges(int variant)
    {
        // Given: the same admitted real owner snapshot with an independently changed diagnostic count.
        (AdmittedConfiguration configuration, EducationalTrainingState ordinary) = MuonTestContext.Training(
            (OptimizerVariant)variant
        );
        EducationalTrainingState counted = MuonTestContext.WithCount(configuration, ordinary.Snapshot, 1UL << 63);
        // When: both owners apply the same complete finite gradient and active-cohort selection.
        _ = ordinary.ApplyOptimizer(
            MuonTestContext.Gradients(ordinary.Snapshot.Parameters),
            MuonTestContext.Active(MuonTestContext.Plan())
        );
        _ = counted.ApplyOptimizer(
            MuonTestContext.Gradients(counted.Snapshot.Parameters),
            MuonTestContext.Active(MuonTestContext.Plan())
        );
        // Then: exact master/momentum/products agree; only the diagnostic count differs.
        Assert.Equal(ordinary.Snapshot.Parameters.Fingerprint, counted.Snapshot.Parameters.Fingerprint);
        Assert.Equal(
            ordinary.Snapshot.OptimizerState.CohortAges.FirstBetaProduct.ToArray(),
            counted.Snapshot.OptimizerState.CohortAges.FirstBetaProduct.ToArray()
        );
        Assert.Equal(
            ordinary.Snapshot.OptimizerState.CohortAges.SecondBetaProduct.ToArray(),
            counted.Snapshot.OptimizerState.CohortAges.SecondBetaProduct.ToArray()
        );
        Assert.Equal(1UL, ordinary.Snapshot.OptimizerState.CohortAges.UpdateCount);
        Assert.Equal((1UL << 63) + 1, counted.Snapshot.OptimizerState.CohortAges.UpdateCount);
    }

    /// <summary>Overflow must refuse even on an all-frozen transaction, without adopting any generation.</summary>
    /// <param name="variant">Exact admitted Muon branch.</param>
    [Theory]
    [InlineData((int)OptimizerVariant.MuonHybrid32, Label = "muon32-overflow")]
    [InlineData((int)OptimizerVariant.MuonHybridBlockwise8Bit, Label = "muon8-overflow")]
    public void ShouldRetainTheWholeSnapshotWhenDiagnosticCountWouldOverflowWhileAllFrozen(int variant)
    {
        // Given: a fully authenticated maximum diagnostic count and no active cohorts.
        (AdmittedConfiguration configuration, EducationalTrainingState fresh) = MuonTestContext.Training(
            (OptimizerVariant)variant
        );
        EducationalTrainingState owner = MuonTestContext.WithCount(configuration, fresh.Snapshot, ulong.MaxValue);
        EducationalTrainingSnapshot before = owner.Snapshot;
        // When: the normal apply path attempts to advance its diagnostic count.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            owner.ApplyOptimizer(
                MuonTestContext.Gradients(before.Parameters),
                OptimizerStepTestData.AllFrozen(MuonTestContext.Plan())
            )
        );
        // Then: explicit overflow refuses before adoption, with exact snapshot and count retained.
        Assert.Contains("overflow", error.Message, StringComparison.Ordinal);
        Assert.Same(before, owner.Snapshot);
        Assert.Equal(ulong.MaxValue, before.OptimizerState.CohortAges.UpdateCount);
    }

    /// <summary>Current unquantized momentum drives this apply; q8 storage affects only future applies.</summary>
    [Fact]
    public void ShouldUseUnquantizedCurrentMomentumWhenOnlyThePersistedVariantUsesLinearCodes()
    {
        // Given: independent real owners with the same initialized masters and exact scalar configuration.
        (AdmittedConfiguration configuration, EducationalTrainingState linear) = MuonTestContext.Training(
            OptimizerVariant.MuonHybridBlockwise8Bit
        );
        (_, EducationalTrainingState full) = MuonTestContext.Training(OptimizerVariant.MuonHybrid32);
        ParameterShapePlan plan = MuonTestContext.Plan();
        EducationalDiagnosticOptimizerSnapshot before = EducationalDiagnosticOptimizerSnapshot.Capture(
            configuration,
            linear.Snapshot
        );
        // When: one real apply computes each new direction before producing persisted q8 state.
        _ = linear.ApplyOptimizer(MuonTestContext.Gradients(linear.Snapshot.Parameters), MuonTestContext.Active(plan));
        _ = full.ApplyOptimizer(MuonTestContext.Gradients(full.Snapshot.Parameters), MuonTestContext.Active(plan));
        EducationalDiagnosticOptimizerSnapshot after = EducationalDiagnosticOptimizerSnapshot.Capture(
            configuration,
            linear.Snapshot
        );
        // Then: this step's masters agree, lossy momentum differs, and no AdamW-only moment is fabricated.
        Assert.Equal(full.Snapshot.Parameters.Fingerprint, linear.Snapshot.Parameters.Fingerprint);
        int matrix = plan.BlockParameterIndex(0, GraphParameterRole.BlockUpProjectionWeight);
        float[] decoded = Kamerton.Educational.Optimizer.Muon.MuonStateStorage.Decode(
            plan[matrix],
            linear.Snapshot.OptimizerState.Payload[matrix].FirstMoment
        );
        float[] exact = Kamerton.Educational.Optimizer.Muon.MuonStateStorage.Decode(
            plan[matrix],
            full.Snapshot.OptimizerState.Payload[matrix].FirstMoment
        );
        Assert.NotEqual(
            Array.ConvertAll(exact, BitConverter.SingleToInt32Bits),
            Array.ConvertAll(decoded, BitConverter.SingleToInt32Bits)
        );
        Assert.False(after.TryGetParameterState(matrix, out _));
        Assert.True(after.TryGetParameterState(0, out _));
        Assert.False(after.TryGetFirstMomentCodebook(out _));
        Assert.NotEqual(before.SnapshotIdentitySha256, after.SnapshotIdentitySha256);
    }
}
