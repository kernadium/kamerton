using System;
using System.Globalization;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Optimizer.Muon;
using Kamerton.Educational.Runner.Training;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Muon;

/// <summary>Complete-cohort freeze retains real stored bytes and never advances Muon bias products.</summary>
public sealed class MuonFreezeTests
{
    /// <summary>Repeated all-frozen applies change only diagnostic count among optimizer payload records.</summary>
    [Theory]
    [InlineData((int)OptimizerVariant.MuonHybrid32, Label = "muon32-all-frozen")]
    [InlineData((int)OptimizerVariant.MuonHybridBlockwise8Bit, Label = "muon8-all-frozen")]
    public void ShouldRetainStoredBitsWhenEveryMuonAndRemainderCohortIsFrozen(int variant)
    {
        // Given: a nonfresh complete state after a real ordinary optimizer update.
        (_, EducationalTrainingState owner) = MuonTestContext.Training((OptimizerVariant)variant);
        ParameterShapePlan plan = MuonTestContext.Plan();
        _ = owner.ApplyOptimizer(MuonTestContext.Gradients(owner.Snapshot.Parameters), MuonTestContext.Active(plan));
        EducationalTrainingSnapshot retained = owner.Snapshot;
        TensorPackRecord[] before = OptimizerStateRecords.CreateRecords(plan, retained.OptimizerState);
        FreezeSelection frozen = OptimizerStepTestData.AllFrozen(plan);
        // When: two real transactions keep every cohort inactive.
        for (int repeat = 0; repeat < 2; repeat++)
        {
            _ = owner.ApplyOptimizer(MuonTestContext.Gradients(owner.Snapshot.Parameters), frozen);
        }
        TensorPackRecord[] after = OptimizerStateRecords.CreateRecords(plan, owner.Snapshot.OptimizerState);
        // Then: all stored moment/code/scale/product records and parameter bits remain exact.
        Assert.Equal(retained.Parameters.Fingerprint, owner.Snapshot.Parameters.Fingerprint);
        for (int index = 0; index < before.Length; index++)
        {
            Assert.Equal(before[index].Name, after[index].Name);
            if (before[index].Name != "optimizer_state.update_count")
            {
                Assert.Equal(before[index].Payload.ToArray(), after[index].Payload.ToArray());
            }
        }
        Assert.Equal(3UL, owner.Snapshot.OptimizerState.CohortAges.UpdateCount);
        Assert.Equal(1UL, retained.OptimizerState.CohortAges.UpdateCount);
    }

    /// <summary>Partial active sets preserve one neuron's complete row/row/column storage.</summary>
    [Theory]
    [InlineData((int)OptimizerVariant.MuonHybrid32, Label = "muon32-frozen-neuron")]
    [InlineData((int)OptimizerVariant.MuonHybridBlockwise8Bit, Label = "muon8-frozen-neuron")]
    public void ShouldResumeRetainedMomentumWhenOneNeuronIsFrozenThenUnfrozen(int variant)
    {
        // Given: a nonfresh state and one complete intermediate cohort selected for freeze.
        (_, EducationalTrainingState owner) = MuonTestContext.Training((OptimizerVariant)variant);
        ParameterShapePlan plan = MuonTestContext.Plan();
        OptimizerCohortLayout cohorts = OptimizerCohortLayout.Create(plan);
        _ = owner.ApplyOptimizer(MuonTestContext.Gradients(owner.Snapshot.Parameters), MuonTestContext.Active(plan));
        EducationalTrainingSnapshot before = owner.Snapshot;
        FreezeSelection frozen = FreezeSelection.Create(
            cohorts,
            [cohorts.GetIntermediateCohortOrdinal(0, 0).ToString(CultureInfo.InvariantCulture)]
        );
        // When: active peers update, followed by an ordinary unfreeze without catch-up or reset.
        EducationalTrainingSnapshot held = owner.ApplyOptimizer(MuonTestContext.Gradients(before.Parameters), frozen);
        _ = owner.ApplyOptimizer(MuonTestContext.Gradients(held.Parameters), MuonTestContext.Active(plan));
        // Then: the held neuron has exact pre-freeze storage and all Muon product slots stay one.
        for (int index = 0; index < plan.Count; index++)
        {
            if (!MuonBlockLayout.Owns(plan[index]))
            {
                continue;
            }
            MuonBlockLayout layout = new(plan[index]);
            float[] oldValues = MuonStateStorage.Decode(plan[index], before.OptimizerState.Payload[index].FirstMoment);
            float[] heldValues = MuonStateStorage.Decode(plan[index], held.OptimizerState.Payload[index].FirstMoment);
            for (int model = 0; model < layout.ModelWidth; model++)
            {
                Assert.Equal(
                    BitConverter.SingleToInt32Bits(oldValues[layout.Element(0, model)]),
                    BitConverter.SingleToInt32Bits(heldValues[layout.Element(0, model)])
                );
            }
            if (before.OptimizerState.Payload[index].FirstMoment is MuonMomentumStorage oldCodes)
            {
                MuonMomentumStorage heldCodes = Assert.IsType<MuonMomentumStorage>(
                    held.OptimizerState.Payload[index].FirstMoment
                );
                for (int model = 0; model < layout.ModelWidth; model++)
                {
                    Assert.Equal(oldCodes.Codes[layout.Element(0, model)], heldCodes.Codes[layout.Element(0, model)]);
                }
                Assert.Equal(
                    BitConverter.SingleToInt32Bits(oldCodes.Scales[layout.Scale(0, 0)]),
                    BitConverter.SingleToInt32Bits(heldCodes.Scales[layout.Scale(0, 0)])
                );
            }
        }
        MuonCohortTransition.RequireMuonProducts(cohorts, owner.Snapshot.OptimizerState.CohortAges);
        Assert.Equal(3UL, owner.Snapshot.OptimizerState.CohortAges.UpdateCount);
    }
}
