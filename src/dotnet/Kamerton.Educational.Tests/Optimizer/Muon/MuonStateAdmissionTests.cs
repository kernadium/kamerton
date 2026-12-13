using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Optimizer.Muon;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Tests.Optimizer.State;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Muon;

/// <summary>Role-owned state and positive-one cohort invariants are independent of tensor size and count.</summary>
public sealed class MuonStateAdmissionTests
{
    /// <summary>Only authenticated block matrices get Muon storage, even below AdamW's q8 threshold.</summary>
    [Theory]
    [InlineData((int)OptimizerVariant.MuonHybrid32, Label = "muon32-role-policy")]
    [InlineData((int)OptimizerVariant.MuonHybridBlockwise8Bit, Label = "muon8-role-policy")]
    public void ShouldKeepLargeBoundaryMomentsBinary32WhenSmallBlockMatricesUseMuon(int variant)
    {
        // Given: a4096-element input matrix and tiny128-element block matrices.
        ParameterShapePlan plan = ParameterShapePlan.Create(new ModelConfiguration(64, 64, 2, 1, 2, true, 1e-6));
        MutableCodecParameterSource source = new(plan, new string('1', 64));
        // When: ordinary state creation uses the exact specified graph roles, not rank or threshold alone.
        OptimizerState state = OptimizerStateFactory.Create(
            MuonTestContext.Configuration((OptimizerVariant)variant),
            plan,
            source
        );
        // Then: large boundary state has two fp32 moments; every small Muon matrix has only its momentum.
        Assert.IsType<Binary32MomentStorage>(state.Payload[0].FirstMoment);
        Assert.IsType<Binary32MomentStorage>(state.Payload[0].SecondMoment);
        Assert.True(state.Payload[0].HasSecondMoment);
        for (int index = 0; index < plan.Count; index++)
        {
            if (!MuonBlockLayout.Owns(plan[index]))
            {
                continue;
            }
            Assert.False(state.Payload[index].HasSecondMoment);
            Assert.Throws<OptimizerException>(() => state.Payload[index].SecondMoment);
            if ((OptimizerVariant)variant == OptimizerVariant.MuonHybridBlockwise8Bit)
            {
                Assert.IsType<MuonMomentumStorage>(state.Payload[index].FirstMoment);
            }
            else
            {
                Assert.IsType<MuonBinary32MomentumStorage>(state.Payload[index].FirstMoment);
            }
        }
    }

    /// <summary>Muon cohorts cannot smuggle an AdamW age into an otherwise valid authenticated state.</summary>
    [Theory]
    [InlineData((int)OptimizerVariant.MuonHybrid32, Label = "muon32-age-refusal")]
    [InlineData((int)OptimizerVariant.MuonHybridBlockwise8Bit, Label = "muon8-age-refusal")]
    public void ShouldRefuseBeforeComputationWhenMuonCohortProductsAreNotPositiveOne(int variant)
    {
        // Given: a complete fresh payload and one otherwise-valid positive product changed to a half.
        ParameterShapePlan plan = MuonTestContext.Plan();
        MutableCodecParameterSource source = new(plan, new string('1', 64));
        OptimizerState state = OptimizerStateFactory.Create(
            MuonTestContext.Configuration((OptimizerVariant)variant),
            plan,
            source
        );
        float[] products = state.CohortAges.FirstBetaProduct.ToArray();
        int ordinal = checked((int)OptimizerCohortLayout.Create(plan).GetIntermediateCohortOrdinal(0, 0));
        products[ordinal] = 0.5F;
        // When: construction authenticates Muon products before an update can begin.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerState.CreateAuthenticated(
                state.Payload,
                UpdateCohortAgeState.CreateAuthenticated(
                    (ulong)products.Length,
                    products,
                    state.CohortAges.SecondBetaProduct,
                    0
                ),
                state.ParameterGenerationId
            )
        );
        // Then: the exact invariant fires and the original state retains its positive-one word.
        Assert.Contains("positive one", error.Message, StringComparison.Ordinal);
        Assert.Equal(0x3f800000, BitConverter.SingleToInt32Bits(state.CohortAges.FirstBetaProduct[ordinal]));
    }
}
