using System;
using System.Globalization;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Optimizer.AdamW;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Tests.Parameter.Registry;
using Kamerton.OptimizerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer;

/// <summary>Verifies complete AdamW32 parameter-and-state step candidates.</summary>
public sealed class OptimizerStepTests
{
    /// <summary>Verifies one full first step preserves the external scalar known answer.</summary>
    [Fact]
    public void ShouldPublishMatchingGenerationWhenAdamW32AppliesFirstStep()
    {
        // Given: Fresh state whose first parameter element has the scalar inputs
        OptimizerStepFixture fixture = OptimizerStepTestData.Create(OptimizerVariant.AdamW32, firstGradient: 0.5F);
        float original = OptimizerStepTestData.ParameterValues(fixture.Parameters, 0)[0];

        // When: The optimizer constructs one complete private parameter-and-state candidate
        OptimizerStepResult result = OptimizerStepTestData.Apply(
            fixture,
            fixture.State,
            OptimizerStepTestData.EmptyFreeze(fixture.Plan)
        );

        // Then: Exact KAT words, immutable inputs, and next-generation identity all agree
        float nextParameter = OptimizerStepTestData.ParameterValues(result.Parameters, 0)[0];
        OptimizerParameterMomentState nextMoments = result.Candidate.OptimizerState.Payload[0];
        Assert.Equal(0x3F7D_2F1BU, Bits(nextParameter));
        Assert.Equal(0x3D4C_CCD0U, Bits(Assert.IsType<Binary32MomentStorage>(nextMoments.FirstMoment).Values[0]));
        Assert.Equal(0x3983_1200U, Bits(Assert.IsType<Binary32MomentStorage>(nextMoments.SecondMoment).Values[0]));
        Assert.Equal(0x3F80_0000U, Bits(original));
        Assert.Equal(0x3F80_0000U, Bits(OptimizerStepTestData.ParameterValues(fixture.Parameters, 0)[0]));
        Assert.Equal(0UL, fixture.State.CohortAges.UpdateCount);
        Assert.Equal(1UL, result.Candidate.OptimizerState.CohortAges.UpdateCount);
        Assert.Equal(
            result.Parameters.ParameterGenerationId.Value,
            result.Candidate.OptimizerState.ParameterGenerationId.Value
        );
    }

    /// <summary>Verifies an all-frozen apply changes only the root update receipt.</summary>
    [Fact]
    public void ShouldPreserveParametersMomentsAndProductsWhenEveryCohortIsFrozen()
    {
        // Given: Fresh AdamW32 state and a freeze selection containing every update cohort
        OptimizerStepFixture fixture = OptimizerStepTestData.Create(OptimizerVariant.AdamW32, firstGradient: 0.5F);
        FreezeSelection allFrozen = OptimizerStepTestData.AllFrozen(fixture.Plan);

        // When: The complete optimizer step is applied with no active cohort
        OptimizerStepResult result = OptimizerStepTestData.Apply(fixture, fixture.State, allFrozen);

        // Then: Logical values, fingerprint and age products are exact while update_count and transaction generation
        // advance
        for (int parameterIndex = 0; parameterIndex < fixture.Plan.Count; parameterIndex++)
        {
            Assert.Equal(
                OptimizerStepTestData.ParameterValues(fixture.Parameters, parameterIndex),
                OptimizerStepTestData.ParameterValues(result.Parameters, parameterIndex)
            );
            Binary32MomentStorage oldFirst = Assert.IsType<Binary32MomentStorage>(
                fixture.State.Payload[parameterIndex].FirstMoment
            );
            Binary32MomentStorage nextFirst = Assert.IsType<Binary32MomentStorage>(
                result.Candidate.OptimizerState.Payload[parameterIndex].FirstMoment
            );
            Binary32MomentStorage oldSecond = Assert.IsType<Binary32MomentStorage>(
                fixture.State.Payload[parameterIndex].SecondMoment
            );
            Binary32MomentStorage nextSecond = Assert.IsType<Binary32MomentStorage>(
                result.Candidate.OptimizerState.Payload[parameterIndex].SecondMoment
            );
            Assert.Equal(oldFirst.Values.ToArray(), nextFirst.Values.ToArray());
            Assert.Equal(oldSecond.Values.ToArray(), nextSecond.Values.ToArray());
        }

        Assert.Equal(
            fixture.State.CohortAges.FirstBetaProduct.ToArray(),
            result.Candidate.OptimizerState.CohortAges.FirstBetaProduct.ToArray()
        );
        Assert.Equal(
            fixture.State.CohortAges.SecondBetaProduct.ToArray(),
            result.Candidate.OptimizerState.CohortAges.SecondBetaProduct.ToArray()
        );
        Assert.Equal(1UL, result.Candidate.OptimizerState.CohortAges.UpdateCount);
        Assert.NotEqual(fixture.Parameters.ParameterGenerationId, result.Parameters.ParameterGenerationId);
        Assert.Equal(fixture.Parameters.Fingerprint, result.Parameters.Fingerprint);
        Assert.NotEqual(fixture.Parameters[0].Tensor.StorageIdentity, result.Parameters[0].Tensor.StorageIdentity);
    }

    /// <summary>Verifies update_count is a receipt and never a bias-correction authority.</summary>
    [Fact]
    public void ShouldProduceSameMathWhenOnlyRootUpdateCountDiffers()
    {
        // Given: Two immutable states with identical payload/products but different receipts
        OptimizerStepFixture fixture = OptimizerStepTestData.Create(OptimizerVariant.AdamW32, firstGradient: 0.5F);
        UpdateCohortAgeState alternateAges = UpdateCohortAgeState.CreateAuthenticated(
            (ulong)fixture.State.CohortAges.FirstBetaProduct.Length,
            fixture.State.CohortAges.FirstBetaProduct,
            fixture.State.CohortAges.SecondBetaProduct,
            updateCount: 73
        );
        OptimizerState alternateState = OptimizerState.CreateAuthenticated(
            fixture.State.Payload,
            alternateAges,
            fixture.State.ParameterGenerationId
        );

        // When: Both states apply the same gradients through independent transactions
        FreezeSelection noFreeze = OptimizerStepTestData.EmptyFreeze(fixture.Plan);
        OptimizerStepResult baseline = OptimizerStepTestData.Apply(fixture, fixture.State, noFreeze);
        OptimizerStepResult alternate = OptimizerStepTestData.Apply(fixture, alternateState, noFreeze);

        // Then: Every mathematical field matches and only the root receipt remains different
        Assert.Equal(baseline.Parameters.ParameterGenerationId, alternate.Parameters.ParameterGenerationId);
        for (int parameterIndex = 0; parameterIndex < fixture.Plan.Count; parameterIndex++)
        {
            Assert.Equal(
                OptimizerStepTestData.ParameterValues(baseline.Parameters, parameterIndex),
                OptimizerStepTestData.ParameterValues(alternate.Parameters, parameterIndex)
            );
            AssertMomentPairEqual(
                baseline.Candidate.OptimizerState.Payload[parameterIndex],
                alternate.Candidate.OptimizerState.Payload[parameterIndex]
            );
        }

        Assert.Equal(
            baseline.Candidate.OptimizerState.CohortAges.FirstBetaProduct.ToArray(),
            alternate.Candidate.OptimizerState.CohortAges.FirstBetaProduct.ToArray()
        );
        Assert.Equal(1UL, baseline.Candidate.OptimizerState.CohortAges.UpdateCount);
        Assert.Equal(74UL, alternate.Candidate.OptimizerState.CohortAges.UpdateCount);
    }

    private static void AssertMomentPairEqual(
        OptimizerParameterMomentState expected,
        OptimizerParameterMomentState actual
    )
    {
        Assert.Equal(
            Assert.IsType<Binary32MomentStorage>(expected.FirstMoment).Values.ToArray(),
            Assert.IsType<Binary32MomentStorage>(actual.FirstMoment).Values.ToArray()
        );
        Assert.Equal(
            Assert.IsType<Binary32MomentStorage>(expected.SecondMoment).Values.ToArray(),
            Assert.IsType<Binary32MomentStorage>(actual.SecondMoment).Values.ToArray()
        );
    }

    private static uint Bits(float value)
    {
        return unchecked((uint)BitConverter.SingleToInt32Bits(value));
    }
}

internal static class OptimizerStepTestData
{
    internal static OptimizerStepFixture Create(OptimizerVariant optimizerVariant, float firstGradient)
    {
        ModelConfiguration model = ParameterRegistryTestData.Configuration(outputBias: true);
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        CandidateFixture parameterCandidates = ParameterRegistryTestData.Candidates(model);
        ParameterRegistry parameters = ParameterRegistry.CreateInitial(model, parameterCandidates.Candidates);
        GradientRegistry gradients = CreateGradients(parameters, firstGradient);
        OptimizerConfiguration optimizer = Configuration(optimizerVariant);
        OptimizerState state = OptimizerStateFactory.Create(
            optimizer,
            plan,
            new OptimizerParameterSourceAdapter(parameters)
        );
        return new OptimizerStepFixture(plan, optimizer, parameters, gradients, state);
    }

    internal static OptimizerStepResult Apply(
        OptimizerStepFixture fixture,
        OptimizerState state,
        FreezeSelection freezeSelection
    )
    {
        IOptimizerParameterSource parameters = new OptimizerParameterSourceAdapter(fixture.Parameters);
        IOptimizerGradientSource gradients = new OptimizerGradientSourceAdapter(fixture.Gradients);
        OptimizerStepRequest request = new(parameters, gradients, state, freezeSelection);
        OptimizerParameterUpdateTransactionAdapter transaction = new(fixture.Parameters);
        OptimizerStepCandidate candidate = new AdamWOptimizer(fixture.Optimizer, fixture.Plan).Step(
            request,
            transaction
        );
        OptimizerParameterSourceAdapter nextSource = Assert.IsType<OptimizerParameterSourceAdapter>(
            candidate.ParameterSource
        );
        return new OptimizerStepResult(candidate, nextSource.Registry);
    }

    internal static FreezeSelection AllFrozen(ParameterShapePlan plan)
    {
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        string[] ordinals = new string[checked((int)layout.CohortCount)];
        for (int cohortIndex = 0; cohortIndex < ordinals.Length; cohortIndex++)
        {
            ordinals[cohortIndex] = cohortIndex.ToString(CultureInfo.InvariantCulture);
        }

        return FreezeSelection.Create(layout, ordinals);
    }

    internal static FreezeSelection EmptyFreeze(ParameterShapePlan plan)
    {
        return FreezeSelection.Create(OptimizerCohortLayout.Create(plan), []);
    }

    internal static float[] ParameterValues(ParameterRegistry registry, int parameterIndex)
    {
        return registry[parameterIndex].Tensor.GetReadOnlyStorage<float>().ToArray();
    }

    private static OptimizerConfiguration Configuration(OptimizerVariant variant)
    {
        return new OptimizerConfiguration(
            variant,
            learningRate: 0.01,
            betaOne: 0.9,
            betaTwo: 0.999,
            optimizerEpsilon: 1.0E-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );
    }

    private static GradientRegistry CreateGradients(ParameterRegistry parameters, float firstGradient)
    {
        return SparseGradientTestData.FirstParameter(parameters, 0, firstGradient);
    }
}

internal sealed record OptimizerStepFixture(
    ParameterShapePlan Plan,
    OptimizerConfiguration Optimizer,
    ParameterRegistry Parameters,
    GradientRegistry Gradients,
    OptimizerState State
);

internal sealed record OptimizerStepResult(OptimizerStepCandidate Candidate, ParameterRegistry Parameters);
