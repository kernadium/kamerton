using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.Reset;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Reset;
using Kamerton.TestSupport.Parameter;
using Xunit;

namespace Kamerton.Educational.Tests.Neurons.ResetOperations;

/// <summary>Verifies a complete AdamW32 neuron-reset candidate and its evidence bindings.</summary>
public sealed class WhenNeuronResetOperationBuildsAdamW32Candidate
{
    /// <summary>Verifies all mutable domains advance together while update_count is unchanged.</summary>
    [Fact]
    public void ShouldBuildOneBoundCandidateWhenAdamW32ResetIsValid()
    {
        // Given: Authenticated nonfresh state, one prior ledger generation, and reset material
        NeuronResetOperationFixture fixture = NeuronResetOperationTestData.Create(
            OptimizerVariant.AdamW32,
            modelDim: 2,
            intermediateDim: 3,
            coordinates: [new NeuronCoordinate(0, 1)]
        );
        float[][] currentParameters = NeuronResetOperationAssertions.ParameterSnapshot(fixture.Parameters);
        string currentGeneration = fixture.Parameters.ParameterGenerationId.Value;

        // When: The optimizer builds one complete private reset candidate
        NeuronResetCandidate candidate = NeuronResetOperationTestData.Apply(fixture);

        // Then: Parameters, moments, products, ledger, and event share exact new identities
        OptimizerParameterSourceAdapter nextSource = Assert.IsType<OptimizerParameterSourceAdapter>(
            candidate.ParameterSource
        );
        Assert.NotEqual(currentGeneration, nextSource.Registry.ParameterGenerationId.Value);
        Assert.Equal(
            nextSource.Registry.ParameterGenerationId.Value,
            candidate.OptimizerState.ParameterGenerationId.Value
        );
        Assert.Equal(nextSource.Registry.ParameterGenerationId.Value, candidate.ResetEvent.PostParameterGenerationId);
        Assert.Equal(currentGeneration, candidate.ResetEvent.PreParameterGenerationId);
        Assert.Equal(
            fixture.Request.Authority.GenerationLedgerSha256,
            candidate.ResetEvent.PreNeuronResetGenerationLedgerSha256
        );
        Assert.Equal(candidate.GenerationLedgerSha256, candidate.ResetEvent.PostNeuronResetGenerationLedgerSha256);
        Assert.Equal(
            NeuronResetGenerationLedgerCodec.Hash(candidate.GenerationLedgerPayload),
            candidate.GenerationLedgerSha256
        );
        Assert.Equal(NeuronResetEventCodec.Hash(candidate.EventPayload), candidate.EventSha256);
        Assert.Equal(
            NeuronResetGenerationLedgerCodec.Encode(fixture.Plan, candidate.GenerationLedger),
            candidate.GenerationLedgerPayload.ToArray()
        );
        Assert.Equal(NeuronResetEventCodec.Encode(candidate.ResetEvent), candidate.EventPayload.ToArray());

        NeuronResetGenerationEntry ledgerEntry = Assert.Single(candidate.GenerationLedger.NeuronResetGenerationEntries);
        Assert.Equal(2, ledgerEntry.NeuronResetGeneration);
        NeuronResetEventSlice eventSlice = Assert.Single(candidate.ResetEvent.SelectedSlices);
        Assert.Equal(2, eventSlice.NeuronResetGeneration);
        Assert.Equal(NeuronResetOperationTestData.ActionIdentity, candidate.ResetEvent.ActionIdentitySha256);
        Assert.Equal(NeuronResetOperationTestData.PolicyIdentity, candidate.ResetEvent.PolicyIdentitySha256);
        Assert.Equal("0x0000000000000123", candidate.ResetEvent.ParameterSeed);
        AssertSliceDigests(fixture.Plan, eventSlice);
        NeuronResetOperationAssertions.AssertResetParameterInventory(
            fixture,
            nextSource.Registry,
            candidate.ResetEvent.SelectedSlices
        );
        AssertResetMoments(fixture, candidate.OptimizerState);
        AssertResetProducts(fixture, candidate.OptimizerState, eventSlice);

        // And: Current inputs remain byte-for-byte unchanged after private candidate construction
        NeuronResetOperationAssertions.AssertParameterSnapshot(fixture.Parameters, currentParameters);
        Assert.Equal(currentGeneration, fixture.Parameters.ParameterGenerationId.Value);
        Assert.Equal(NeuronResetOperationTestData.UpdateCount, fixture.State.CohortAges.UpdateCount);
        Assert.Equal(0.5F, fixture.State.CohortAges.FirstBetaProduct[0]);
        Assert.Equal(fixture.InitialLedgerPayload, fixture.Request.Authority.GenerationLedgerPayload.ToArray());
        Assert.Equal(1, fixture.Provider.CallCount);
    }

    private static void AssertSliceDigests(ParameterShapePlan plan, NeuronResetEventSlice eventSlice)
    {
        NeuronResetSelection selection = new(
            eventSlice.BlockNumber,
            eventSlice.IntermediateIndex,
            eventSlice.UpdateCohortOrdinal,
            eventSlice.NeuronResetGeneration
        );
        ParameterShapeDescriptor up = NeuronResetOperationAssertions.Find(
            plan,
            GraphParameterRole.BlockUpProjectionWeight
        );
        ParameterShapeDescriptor gate = NeuronResetOperationAssertions.Find(
            plan,
            GraphParameterRole.BlockGateProjectionWeight
        );
        ParameterShapeDescriptor down = NeuronResetOperationAssertions.Find(
            plan,
            GraphParameterRole.BlockDownProjectionWeight
        );
        Assert.Equal(
            NeuronResetSliceDigest.Hash(
                up.Name,
                NeuronResetOperationTestData.SliceValues(selection, ResetTestSliceKind.Up, checked((int)up.Shape[1]))
            ),
            eventSlice.UpProjectionRowSha256
        );
        Assert.Equal(
            NeuronResetSliceDigest.Hash(
                gate.Name,
                NeuronResetOperationTestData.SliceValues(
                    selection,
                    ResetTestSliceKind.Gate,
                    checked((int)gate.Shape[1])
                )
            ),
            eventSlice.GateProjectionRowSha256
        );
        Assert.Equal(
            NeuronResetSliceDigest.Hash(
                down.Name,
                NeuronResetOperationTestData.SliceValues(
                    selection,
                    ResetTestSliceKind.Down,
                    checked((int)down.Shape[0])
                )
            ),
            eventSlice.DownProjectionColumnSha256
        );
    }

    private static void AssertResetMoments(NeuronResetOperationFixture fixture, OptimizerState nextState)
    {
        for (int parameterIndex = 0; parameterIndex < fixture.Plan.Count; parameterIndex++)
        {
            int[] resetIndices = NeuronResetOperationAssertions.ResetElementIndices(
                fixture.Plan[parameterIndex],
                fixture.Request.Authority.SelectedCoordinates
            );
            HashSet<int> reset = [.. resetIndices];
            AssertBinaryMoment(
                fixture.State.Payload[parameterIndex].FirstMoment,
                nextState.Payload[parameterIndex].FirstMoment,
                reset
            );
            AssertBinaryMoment(
                fixture.State.Payload[parameterIndex].SecondMoment,
                nextState.Payload[parameterIndex].SecondMoment,
                reset
            );
        }
    }

    private static void AssertBinaryMoment(
        OptimizerMomentStorage priorStorage,
        OptimizerMomentStorage nextStorage,
        HashSet<int> reset
    )
    {
        ReadOnlySpan<float> prior = Assert.IsType<Binary32MomentStorage>(priorStorage).Values;
        ReadOnlySpan<float> next = Assert.IsType<Binary32MomentStorage>(nextStorage).Values;
        for (int index = 0; index < next.Length; index++)
        {
            int expectedBits = reset.Contains(index) ? 0 : BitConverter.SingleToInt32Bits(prior[index]);
            Assert.Equal(expectedBits, BitConverter.SingleToInt32Bits(next[index]));
        }
    }

    private static void AssertResetProducts(
        NeuronResetOperationFixture fixture,
        OptimizerState nextState,
        NeuronResetEventSlice eventSlice
    )
    {
        Assert.Equal(NeuronResetOperationTestData.UpdateCount, nextState.CohortAges.UpdateCount);
        for (int index = 0; index < nextState.CohortAges.FirstBetaProduct.Length; index++)
        {
            bool selected = checked((ulong)index) == eventSlice.UpdateCohortOrdinal;
            Assert.Equal(selected ? 1.0F : 0.5F, nextState.CohortAges.FirstBetaProduct[index]);
            Assert.Equal(selected ? 1.0F : 0.25F, nextState.CohortAges.SecondBetaProduct[index]);
        }

        Assert.Equal(fixture.State.CohortAges.UpdateCount, nextState.CohortAges.UpdateCount);
    }
}

/// <summary>Verifies late transaction failures cannot publish or mutate reset state.</summary>
public sealed class WhenNeuronResetOperationFailsLate
{
    /// <summary>Verifies completion failure and unchanged generation both refuse atomically.</summary>
    /// <param name="failureMode">The injected late failure.</param>
    [Theory]
    [InlineData("throw-on-complete", Label = "completion-exception")]
    [InlineData("unchanged-generation", Label = "generation-did-not-advance")]
    public void ShouldExposeNoCandidateWhenPrivateCompletionFails(string failureMode)
    {
        // Given: A valid reset whose private transaction fails only after every block was written
        NeuronResetOperationFixture fixture = NeuronResetOperationTestData.Create(
            OptimizerVariant.AdamW32,
            modelDim: 2,
            intermediateDim: 3,
            coordinates: [new NeuronCoordinate(0, 1)]
        );
        float[][] currentParameters = NeuronResetOperationAssertions.ParameterSnapshot(fixture.Parameters);
        float[] currentProducts = fixture.State.CohortAges.FirstBetaProduct.ToArray();
        byte[] currentLedger = fixture.Request.Authority.GenerationLedgerPayload.ToArray();
        LateFailingNeuronResetTransaction transaction = new(fixture.Parameters, failureMode);
        NeuronResetCandidate? candidate = null;

        // When: Completion throws or returns the unchanged source generation
        void Apply()
        {
            candidate = NeuronResetOperation.Apply(
                fixture.Plan,
                fixture.Optimizer,
                fixture.Configuration.ConfigurationSha256,
                fixture.Request,
                fixture.Provider,
                transaction
            );
        }

        // Then: No composite escapes and every caller-owned input remains unchanged
        Assert.Throws<OptimizerException>(Apply);
        Assert.Null(candidate);
        Assert.True(transaction.WriteCount > 0);
        NeuronResetOperationAssertions.AssertParameterSnapshot(fixture.Parameters, currentParameters);
        Assert.Equal(currentProducts, fixture.State.CohortAges.FirstBetaProduct.ToArray());
        Assert.Equal(currentLedger, fixture.Request.Authority.GenerationLedgerPayload.ToArray());
        Assert.Equal(NeuronResetOperationTestData.UpdateCount, fixture.State.CohortAges.UpdateCount);
        Assert.Equal(1, fixture.Provider.CallCount);
    }
}

/// <summary>Verifies a candidate refuses mismatched typed and byte artifact members.</summary>
public sealed class WhenNeuronResetCandidateArtifactsAreRebound
{
    /// <summary>Verifies one changed artifact byte cannot enter an otherwise valid candidate.</summary>
    /// <param name="member">The artifact member whose bytes are changed.</param>
    [Theory]
    [InlineData("ledger", Label = "ledger-payload")]
    [InlineData("event", Label = "event-payload")]
    public void ShouldRefuseCandidateWhenArtifactMemberDiffers(string member)
    {
        // Given: One valid complete candidate and one copied artifact payload with a changed byte
        NeuronResetOperationFixture fixture = NeuronResetOperationTestData.Create(
            OptimizerVariant.AdamW32,
            modelDim: 2,
            intermediateDim: 3,
            coordinates: [new NeuronCoordinate(0, 1)]
        );
        NeuronResetCandidate valid = NeuronResetOperationTestData.Apply(fixture);
        byte[] ledgerPayload = valid.GenerationLedgerPayload.ToArray();
        byte[] eventPayload = valid.EventPayload.ToArray();
        byte[] changed = member == "ledger" ? ledgerPayload : eventPayload;
        changed[^1] ^= 1;

        // When: The mismatched member is used to construct a supposedly complete candidate
        void Construct()
        {
            _ = new NeuronResetCandidate(
                fixture.Plan,
                fixture.Request,
                valid.ParameterSource,
                valid.OptimizerState,
                valid.GenerationLedger,
                ledgerPayload,
                valid.GenerationLedgerSha256,
                valid.ResetEvent,
                eventPayload,
                valid.EventSha256
            );
        }

        // Then: Whole-composite authentication refuses publication
        Assert.Throws<OptimizerException>(Construct);
    }

    /// <summary>Verifies internally coherent event substitutions still fail cross-member joins.</summary>
    /// <param name="member">The coherently replaced event member.</param>
    /// <param name="expectedMessage">The refusal of the join check the row is named for.</param>
    [Theory]
    [InlineData("post-generation", IdentitiesDisagree, Label = "post-parameter-generation")]
    [InlineData("post-ledger", IdentitiesDisagree, Label = "post-ledger-identity")]
    [InlineData("optimizer-variant", IdentitiesDisagree, Label = "optimizer-variant")]
    [InlineData(
        "lineage",
        "Reset candidate ledger, request, and event provenance disagree.",
        Label = "initialization-lineage"
    )]
    [InlineData(
        "slice-generation",
        "Reset candidate event slice disagrees with its request, plan, or ledger.",
        Label = "slice-ledger-generation"
    )]
    public void ShouldRefuseCandidateWhenCoherentEventSubstitutionBreaksJoin(string member, string expectedMessage)
    {
        // Given: A valid candidate, an event whose replacement value, bytes, hash and post-generation
        // binding agree, and next parameters and state that carry the event's post-generation, so only
        // the named join can refuse. The post-generation row instead keeps the event and moves the
        // next parameters and state to a foreign generation.
        NeuronResetOperationFixture fixture = NeuronResetOperationTestData.Create(
            OptimizerVariant.AdamW32,
            modelDim: 2,
            intermediateDim: 3,
            coordinates: [new NeuronCoordinate(0, 1)]
        );
        NeuronResetCandidate valid = NeuronResetOperationTestData.Apply(fixture);
        NeuronResetEvent substituted =
            member == "post-generation"
                ? valid.ResetEvent
                : NeuronResetEventFactory.BindPostGeneration(SubstituteEvent(valid.ResetEvent, member));
        byte[] substitutedPayload = NeuronResetEventCodec.Encode(substituted);
        OptimizerParameterGenerationId nextGeneration = OptimizerParameterGenerationId.Parse(
            member == "post-generation"
                ? DifferentSha256(valid.ResetEvent.PostParameterGenerationId)
                : substituted.PostParameterGenerationId
        );
        RegeneratedParameterSource nextParameters = new(valid.ParameterSource, nextGeneration);
        OptimizerState nextState = OptimizerState.CreateAuthenticated(
            valid.OptimizerState.Payload,
            valid.OptimizerState.CohortAges,
            nextGeneration
        );

        // When: The coherent substituted event is joined to the matching next parameters and state
        void Construct()
        {
            _ = new NeuronResetCandidate(
                fixture.Plan,
                fixture.Request,
                nextParameters,
                nextState,
                valid.GenerationLedger,
                valid.GenerationLedgerPayload,
                valid.GenerationLedgerSha256,
                substituted,
                substitutedPayload,
                NeuronResetEventCodec.Hash(substitutedPayload)
            );
        }

        // Then: The join check the row is named for refuses the otherwise self-consistent event
        OptimizerException error = Assert.Throws<OptimizerException>(Construct);
        Assert.Equal(expectedMessage, error.Message);
    }

    /// <summary>Verifies a coherent extra ledger advance cannot alter an unselected peer.</summary>
    [Fact]
    public void ShouldRefuseCandidateWhenCoherentLedgerChangesUnselectedCoordinate()
    {
        // Given: A valid candidate plus a coherent ledger/event pair with one extra peer advance
        NeuronResetOperationFixture fixture = NeuronResetOperationTestData.Create(
            OptimizerVariant.AdamW32,
            modelDim: 2,
            intermediateDim: 3,
            coordinates: [new NeuronCoordinate(0, 1)]
        );
        NeuronResetCandidate valid = NeuronResetOperationTestData.Apply(fixture);
        NeuronResetGenerationLedger changedLedger = valid.GenerationLedger.Advance(
            fixture.Plan,
            [new NeuronCoordinate(0, 2)]
        );
        byte[] changedLedgerPayload = NeuronResetGenerationLedgerCodec.Encode(fixture.Plan, changedLedger);
        string changedLedgerSha256 = NeuronResetGenerationLedgerCodec.Hash(changedLedgerPayload);
        NeuronResetEvent changedEvent = RebindPostLedger(valid.ResetEvent, changedLedgerSha256);
        byte[] changedEventPayload = NeuronResetEventCodec.Encode(changedEvent);

        // When: All substituted members agree internally but not with the exact requested advance
        void Construct()
        {
            _ = new NeuronResetCandidate(
                fixture.Plan,
                fixture.Request,
                valid.ParameterSource,
                valid.OptimizerState,
                changedLedger,
                changedLedgerPayload,
                changedLedgerSha256,
                changedEvent,
                changedEventPayload,
                NeuronResetEventCodec.Hash(changedEventPayload)
            );
        }

        // Then: Exact peer-ledger preservation refuses the coherent over-advance
        Assert.Throws<OptimizerException>(Construct);
    }

    private static NeuronResetEvent SubstituteEvent(NeuronResetEvent source, string member)
    {
        NeuronResetEventSlice[] slices = [.. source.SelectedSlices];
        if (member == "slice-generation")
        {
            NeuronResetEventSlice prior = slices[0];
            slices[0] = new NeuronResetEventSlice(
                prior.BlockNumber,
                prior.IntermediateIndex,
                prior.UpdateCohortOrdinal,
                prior.NeuronResetGeneration + 1,
                prior.UpProjectionRowSha256,
                prior.GateProjectionRowSha256,
                prior.DownProjectionColumnSha256
            );
        }

        OptimizerVariant variant =
            member == "optimizer-variant" ? OptimizerVariant.HybridBlockwiseAdamW8Bit : source.OptimizerVariant;
        return new NeuronResetEvent(
            source.ActionIdentitySha256,
            member == "lineage"
                ? DifferentSha256(source.InitializationEventIdentitySha256)
                : source.InitializationEventIdentitySha256,
            source.PolicyIdentitySha256,
            source.ParameterSeed,
            variant,
            slices,
            source.PreParameterGenerationId,
            member == "post-generation"
                ? DifferentSha256(source.PostParameterGenerationId)
                : source.PostParameterGenerationId,
            source.PreNeuronResetGenerationLedgerSha256,
            member == "post-ledger"
                ? DifferentSha256(source.PostNeuronResetGenerationLedgerSha256)
                : source.PostNeuronResetGenerationLedgerSha256
        );
    }

    private static NeuronResetEvent RebindPostLedger(NeuronResetEvent source, string postLedgerSha256)
    {
        return new NeuronResetEvent(
            source.ActionIdentitySha256,
            source.InitializationEventIdentitySha256,
            source.PolicyIdentitySha256,
            source.ParameterSeed,
            source.OptimizerVariant,
            source.SelectedSlices,
            source.PreParameterGenerationId,
            source.PostParameterGenerationId,
            source.PreNeuronResetGenerationLedgerSha256,
            postLedgerSha256
        );
    }

    private const string IdentitiesDisagree =
        "Reset candidate parameter, state, ledger, and event identities disagree.";

    private static string DifferentSha256(string value)
    {
        char first = value[0] == '0' ? '1' : '0';
        return first + value[1..];
    }
}
