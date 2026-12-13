using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.Reset;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.OptimizerSupport;
using Xunit;
using static Kamerton.Optimized.Tests.Optimizer.OptimizerFacadeTestContext;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>Verifies the five frozen optimizer facade operations in dotnet_optimized.</summary>
public sealed class WhenOptimizerFacadeOperationsRun
{
    /// <summary>Verifies create_state owns complete fresh AdamW32 moments and ages.</summary>
    [Fact]
    public void ShouldCreateCompleteFreshStateWhenParametersAreAuthenticated()
    {
        // Given: A complete finite parameter source in canonical graph order.
        ParameterShapePlan plan = ParameterShapePlan.Create(OptimizerFacadeTestContext.Model());
        OptimizerTestParameterSource source = new(
            plan,
            OptimizerFacadeTestContext.InitialGeneration,
            initialValue: 1.0F
        );

        // When: create_state constructs the optimizer-owned candidate.
        OptimizerState state = OptimizerStateFactory.Create(OptimizerFacadeTestContext.Optimizer(), plan, source);

        // Then: Every parameter owns distinct positive-zero moments and fresh ages.
        Assert.Equal(plan.Count, state.Payload.Count);
        Assert.Equal(source.GenerationId, state.ParameterGenerationId);
        Assert.Equal(0UL, state.CohortAges.UpdateCount);
        for (int index = 0; index < state.Payload.Count; index++)
        {
            Binary32MomentStorage first = Assert.IsType<Binary32MomentStorage>(state.Payload[index].FirstMoment);
            Binary32MomentStorage second = Assert.IsType<Binary32MomentStorage>(state.Payload[index].SecondMoment);
            Assert.NotSame(first, second);
            Assert.All(first.Values.ToArray(), value => Assert.Equal(0, Bits(value)));
            Assert.All(second.Values.ToArray(), value => Assert.Equal(0, Bits(value)));
        }
    }

    /// <summary>Verifies dump_state and load_state preserve all three member bytes exactly.</summary>
    [Fact]
    public void ShouldRoundTripCanonicalBytesWhenStateAndLedgerArePersisted()
    {
        // Given: A fresh state and root reset-generation ledger under live bindings.
        ParameterShapePlan plan = ParameterShapePlan.Create(OptimizerFacadeTestContext.Model());
        OptimizerConfiguration optimizer = OptimizerFacadeTestContext.Optimizer();
        OptimizerTestParameterSource source = new(
            plan,
            OptimizerFacadeTestContext.InitialGeneration,
            initialValue: 1.0F
        );
        NeuronResetGenerationLedger ledger = NeuronResetGenerationLedger.CreateRoot(
            OptimizerFacadeTestContext.InitializationSha256
        );
        OptimizerStateBindings bindings = new(
            plan,
            optimizer,
            OptimizerFacadeTestContext.ConfigurationSha256,
            source,
            "fp32"
        );
        OptimizerStateAndLedger candidate = new(
            OptimizerStateFactory.Create(optimizer, plan, source),
            ledger,
            OptimizerFacadeTestContext.ConfigurationSha256
        );

        // When: dump_state, load_state, and dump_state traverse the atomic boundary.
        OptimizerStateArtifactPayloads first = OptimizerStateCodec.Dump(bindings, candidate);
        OptimizerStateAndLedger loaded = OptimizerStateCodec.Load(
            bindings,
            first,
            (ulong)first.DescriptorBytes.Length,
            OptimizerStateArtifactCodec.Hash(first.DescriptorBytes)
        );
        OptimizerStateArtifactPayloads second = OptimizerStateCodec.Dump(bindings, loaded);

        // Then: Descriptor, TensorPack, and ledger identities remain byte-for-byte canonical.
        Assert.Equal(first.DescriptorBytes.ToArray(), second.DescriptorBytes.ToArray());
        Assert.Equal(first.StateTensorPackBytes.ToArray(), second.StateTensorPackBytes.ToArray());
        Assert.Equal(
            first.NeuronResetGenerationLedgerBytes.ToArray(),
            second.NeuronResetGenerationLedgerBytes.ToArray()
        );
        Assert.Equal(ledger, loaded.NeuronResetGenerationLedger);
    }

    /// <summary>Verifies apply_step returns an independent exact AdamW candidate.</summary>
    [Fact]
    public void ShouldBuildIndependentKnownAnswerWhenAdamWStepApplies()
    {
        // Given: Fresh state, one nonzero gradient, and a private parameter transaction.
        ParameterShapePlan plan = ParameterShapePlan.Create(OptimizerFacadeTestContext.Model());
        OptimizerConfiguration optimizer = OptimizerFacadeTestContext.Optimizer();
        OptimizerTestParameterSource source = new(
            plan,
            OptimizerFacadeTestContext.InitialGeneration,
            initialValue: 1.0F
        );
        OptimizerState state = OptimizerStateFactory.Create(optimizer, plan, source);
        OptimizerTestParameterTransaction transaction = new(plan, source);
        OptimizerStepRequest request = new(
            source,
            new OptimizerTestGradientSource(plan, source.GenerationId),
            state,
            FreezeSelection.Create(OptimizerCohortLayout.Create(plan), [])
        );

        // When: apply_step builds a complete private next generation.
        OptimizerStepCandidate candidate = OptimizerStep.Apply(plan, optimizer, request, transaction);
        OptimizerTestParameterSource next = Assert.IsType<OptimizerTestParameterSource>(candidate.ParameterSource);

        // Then: Exact RNE words advance while every current input remains unchanged.
        Assert.Equal(unchecked((int)0x3F7D2F1B), Bits(next.GetValue(0, 0)));
        Assert.Equal(unchecked((int)0x3F800000), Bits(source.GetValue(0, 0)));
        Assert.Equal(1UL, candidate.OptimizerState.CohortAges.UpdateCount);
        Assert.Equal(next.GenerationId, candidate.OptimizerState.ParameterGenerationId);
        Assert.True(transaction.WriteCount > 0);
    }

    /// <summary>Verifies eligible matrices persist and advance through the hybrid q8 path.</summary>
    [Fact]
    public void ShouldRoundTripAndAdvanceQ8StateWhenMatrixIsEligible()
    {
        // Given: A 4096-element matrix, fresh hybrid state, and one nonzero gradient.
        ParameterShapePlan plan = ParameterShapePlan.Create(OptimizerFacadeTestContext.HybridModel());
        OptimizerConfiguration optimizer = OptimizerFacadeTestContext.HybridOptimizer();
        OptimizerTestParameterSource source = new(
            plan,
            OptimizerFacadeTestContext.InitialGeneration,
            initialValue: 1.0F
        );
        OptimizerState initial = OptimizerStateFactory.Create(optimizer, plan, source);
        NeuronResetGenerationLedger ledger = NeuronResetGenerationLedger.CreateRoot(
            OptimizerFacadeTestContext.InitializationSha256
        );
        OptimizerStateBindings bindings = new(
            plan,
            optimizer,
            OptimizerFacadeTestContext.ConfigurationSha256,
            source,
            "fp32"
        );

        // When: The state round-trips canonically and then executes one hybrid-q8 step.
        OptimizerStateArtifactPayloads persisted = OptimizerStateCodec.Dump(
            bindings,
            new OptimizerStateAndLedger(initial, ledger, OptimizerFacadeTestContext.ConfigurationSha256)
        );
        OptimizerStateAndLedger loaded = OptimizerStateCodec.Load(
            bindings,
            persisted,
            (ulong)persisted.DescriptorBytes.Length,
            OptimizerStateArtifactCodec.Hash(persisted.DescriptorBytes)
        );
        OptimizerStepCandidate candidate = OptimizerStep.Apply(
            plan,
            optimizer,
            new OptimizerStepRequest(
                source,
                new OptimizerTestGradientSource(plan, source.GenerationId),
                loaded.OptimizerState,
                FreezeSelection.Create(OptimizerCohortLayout.Create(plan), [])
            ),
            new OptimizerTestParameterTransaction(plan, source)
        );

        // Then: Q8 codes/scales and the exact parameter word advance without mutating PRE state.
        BlockwiseQ8MomentStorage first = Assert.IsType<BlockwiseQ8MomentStorage>(
            candidate.OptimizerState.Payload[0].FirstMoment
        );
        BlockwiseQ8MomentStorage second = Assert.IsType<BlockwiseQ8MomentStorage>(
            candidate.OptimizerState.Payload[0].SecondMoment
        );
        OptimizerTestParameterSource next = Assert.IsType<OptimizerTestParameterSource>(candidate.ParameterSource);
        Assert.Equal(byte.MaxValue, first.Codes[0]);
        Assert.Equal(byte.MaxValue, second.Codes[0]);
        Assert.True(first.Scales[0] > 0.0F);
        Assert.True(second.Scales[0] > 0.0F);
        Assert.Equal(unchecked((int)0x3F7D2F1B), Bits(next.GetValue(0, 0)));
        Assert.Equal(unchecked((int)0x3F800000), Bits(source.GetValue(0, 0)));
        BlockwiseQ8MomentStorage initialFirst = Assert.IsType<BlockwiseQ8MomentStorage>(initial.Payload[0].FirstMoment);
        Assert.Equal(0, Bits(initialFirst.Scales[0]));
    }

    /// <summary>Verifies reset_state refuses authority mismatch without partial writes.</summary>
    [Fact]
    public void ShouldPublishNothingWhenResetConfigurationAuthorityDiffers()
    {
        // Given: A reset request whose configuration digest differs from live authority.
        ParameterShapePlan plan = ParameterShapePlan.Create(OptimizerFacadeTestContext.Model());
        OptimizerConfiguration optimizer = OptimizerFacadeTestContext.Optimizer();
        OptimizerTestParameterSource source = new(
            plan,
            OptimizerFacadeTestContext.InitialGeneration,
            initialValue: 1.0F
        );
        OptimizerState state = OptimizerStateFactory.Create(optimizer, plan, source);
        NeuronResetRequest request = OptimizerFacadeTestContext.ResetRequest(plan, source, state, new string('d', 64));
        OptimizerUnexpectedResetProvider provider = new();
        OptimizerTestParameterTransaction transaction = new(plan, source);

        // When: reset_state authenticates the request before materialization.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            NeuronResetOperation.Apply(
                plan,
                optimizer,
                OptimizerFacadeTestContext.ConfigurationSha256,
                request,
                provider,
                transaction
            )
        );

        // Then: No material request, parameter write, mutation, or candidate is published.
        Assert.Contains("configuration", error.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, provider.CallCount);
        Assert.Equal(0, transaction.WriteCount);
        Assert.Equal(unchecked((int)0x3F800000), Bits(source.GetValue(0, 0)));
        Assert.Equal(0UL, state.CohortAges.UpdateCount);
    }

    /// <summary>Verifies reset_state binds parameters, state, ledger, and event together.</summary>
    [Fact]
    public void ShouldBuildOneIndependentCandidateWhenResetMaterialIsAuthenticated()
    {
        // Given: Fresh state, a root ledger, one selected neuron, and exact slice material.
        ParameterShapePlan plan = ParameterShapePlan.Create(OptimizerFacadeTestContext.Model());
        OptimizerConfiguration optimizer = OptimizerFacadeTestContext.Optimizer();
        OptimizerTestParameterSource source = new(
            plan,
            OptimizerFacadeTestContext.InitialGeneration,
            initialValue: 1.0F
        );
        OptimizerState state = OptimizerStateFactory.Create(optimizer, plan, source);
        NeuronResetRequest request = OptimizerFacadeTestContext.ResetRequest(
            plan,
            source,
            state,
            OptimizerFacadeTestContext.ConfigurationSha256
        );
        OptimizerTestResetProvider provider = new(plan);
        OptimizerTestParameterTransaction transaction = new(plan, source);

        // When: reset_state constructs its complete private candidate.
        NeuronResetCandidate candidate = NeuronResetOperation.Apply(
            plan,
            optimizer,
            OptimizerFacadeTestContext.ConfigurationSha256,
            request,
            provider,
            transaction
        );
        OptimizerTestParameterSource next = Assert.IsType<OptimizerTestParameterSource>(candidate.ParameterSource);

        // Then: All identities advance together while current storage remains unchanged.
        NeuronResetGenerationEntry entry = Assert.Single(candidate.GenerationLedger.NeuronResetGenerationEntries);
        Assert.Equal(1, entry.NeuronResetGeneration);
        Assert.Equal(next.GenerationId, candidate.OptimizerState.ParameterGenerationId);
        Assert.Equal(next.GenerationId.Value, candidate.ResetEvent.PostParameterGenerationId);
        Assert.Equal(1, provider.CallCount);
        Assert.True(transaction.WriteCount > 0);
        Assert.Equal(unchecked((int)0x3F800000), Bits(source.GetValue(2, 0)));
        Assert.Equal(Bits(100.0F), Bits(next.GetValue(2, 0)));
    }
}
