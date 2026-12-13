using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer.Reset;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Reset;
using Kamerton.OptimizerSupport.State;
using Kamerton.TestSupport.Parameter;
using Xunit;
using static Kamerton.Optimized.Tests.Optimizer.OptimizerFacadeTestContext;

namespace Kamerton.Optimized.Tests.Optimizer;

/// <summary>Verifies reset slice identity, sparse replacement, and generation-ledger transitions.</summary>
public sealed class WhenOptimizedOptimizerResetMechanismsRun
{
    /// <summary>Verifies batched slice hashing retains the frozen little-endian bit identity.</summary>
    [Fact]
    public void ShouldMatchCanonicalDigestWhenResetSliceContainsSignedZero()
    {
        // Given: The canonical projection name and bit-sensitive reset values.
        ParameterName parameterName = new("blocks.00000000.up_projection.weight");
        float[] values = [1.0F, -0.0F, 0.5F];

        // When: The optimized batched content path hashes the slice.
        string sha256 = NeuronResetSliceDigest.Hash(parameterName, values);

        // Then: It matches the independently frozen canonical reference digest.
        Assert.Equal("21208f589b8155f31b76338064c310e06454753bab4aa386bea9c4c00417968c", sha256);
    }

    /// <summary>Verifies sparse column replacement crosses q8 block boundaries exactly.</summary>
    [Fact]
    public void ShouldReplaceOnlySelectedColumnsWhenSparseResetCrossesQ8Blocks()
    {
        // Given: A 4,800-element q8 down projection and two distant selected columns.
        ParameterShapePlan plan = ParameterShapePlan.Create(Model(modelWidth: 300, intermediateWidth: 16));
        OptimizerConfiguration optimizer = OptimizerFacadeTestContext.HybridOptimizer();
        OptimizerTestParameterSource source = new(
            plan,
            OptimizerFacadeTestContext.InitialGeneration,
            initialValue: 1.0F
        );
        OptimizerState state = OptimizerStateFactory.Create(optimizer, plan, source);
        NeuronResetRequest request = ResetRequest(
            plan,
            source,
            state,
            [new NeuronCoordinate(0, 1), new NeuronCoordinate(0, 14)]
        );

        // When: The sparse reset streams rows and columns through 256-element blocks.
        NeuronResetCandidate candidate = NeuronResetOperation.Apply(
            plan,
            optimizer,
            OptimizerFacadeTestContext.ConfigurationSha256,
            request,
            new OptimizerTestResetProvider(plan),
            new OptimizerTestParameterTransaction(plan, source)
        );
        OptimizerTestParameterSource next = Assert.IsType<OptimizerTestParameterSource>(candidate.ParameterSource);
        int downIndex = Find(plan, GraphParameterRole.BlockDownProjectionWeight);

        // Then: Selected columns change on both sides of a block edge; neighbors remain exact.
        Assert.Equal(Bits(300.0F), Bits(next.GetValue(downIndex, 1)));
        Assert.Equal(Bits(300.0F), Bits(next.GetValue(downIndex, 14)));
        Assert.Equal(Bits(316.0F), Bits(next.GetValue(downIndex, 257)));
        Assert.Equal(Bits(316.0F), Bits(next.GetValue(downIndex, 270)));
        Assert.Equal(Bits(1.0F), Bits(next.GetValue(downIndex, 256)));
        Assert.Equal(Bits(1.0F), Bits(next.GetValue(downIndex, 271)));
        Assert.IsType<BlockwiseQ8MomentStorage>(candidate.OptimizerState.Payload[downIndex].FirstMoment);
    }

    /// <summary>Verifies the two-pointer ledger merge advances old and new coordinates.</summary>
    [Fact]
    public void ShouldMergeOverlapAndInsertionWhenLedgerAdvances()
    {
        // Given: A sparse ledger containing one ordinary and one maximum-generation entry.
        ParameterShapePlan plan = ParameterShapePlan.Create(Model());
        NeuronResetGenerationLedger ledger = new(
            OptimizerFacadeTestContext.InitializationSha256,
            [
                new NeuronResetGenerationEntry(0, 0, 2),
                new NeuronResetGenerationEntry(0, 2, NeuronResetGenerationLedgerContract.MaximumGeneration),
            ]
        );

        // When: One existing coordinate and one absent coordinate advance together.
        NeuronResetGenerationLedger advanced = ledger.Advance(
            plan,
            [new NeuronCoordinate(0, 0), new NeuronCoordinate(0, 1)]
        );

        // Then: The result is sorted, exact, and leaves the unselected maximum unchanged.
        Assert.Equal(3, advanced.NeuronResetGenerationEntries.Count);
        Assert.Equal(3, advanced.GetGenerationOrZero(new NeuronCoordinate(0, 0)));
        Assert.Equal(1, advanced.GetGenerationOrZero(new NeuronCoordinate(0, 1)));
        Assert.Equal(
            NeuronResetGenerationLedgerContract.MaximumGeneration,
            advanced.GetGenerationOrZero(new NeuronCoordinate(0, 2))
        );
        Assert.Throws<OptimizerException>(() => ledger.Advance(plan, [new NeuronCoordinate(0, 2)]));
    }

    /// <summary>Verifies duplicate and descending reset coordinates never reach transition math.</summary>
    [Fact]
    public void ShouldRefuseNoncanonicalCoordinatesWhenLedgerAdvanceIsRequested()
    {
        // Given: A root ledger under a valid one-block parameter plan.
        ParameterShapePlan plan = ParameterShapePlan.Create(Model());
        NeuronResetGenerationLedger ledger = NeuronResetGenerationLedger.CreateRoot(
            OptimizerFacadeTestContext.InitializationSha256
        );

        // When: Duplicate and descending selections are offered independently.
        OptimizerException duplicate = Assert.Throws<OptimizerException>(() =>
            ledger.Advance(plan, [new NeuronCoordinate(0, 1), new NeuronCoordinate(0, 1)])
        );
        OptimizerException descending = Assert.Throws<OptimizerException>(() =>
            ledger.Advance(plan, [new NeuronCoordinate(0, 2), new NeuronCoordinate(0, 1)])
        );

        // Then: Both fail the same canonical sorted-and-distinct boundary.
        Assert.Contains("sorted", duplicate.Message, StringComparison.Ordinal);
        Assert.Contains("sorted", descending.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies the Optimized neuron bounds admit the last neuron of the plan.</summary>
    [Fact]
    public void ShouldAdvanceTheLastNeuronWhenSelectionSitsOnTheOptimizedBounds()
    {
        // Given: A root ledger under the one-block, three-neuron plan and its Optimized neuron bounds.
        ParameterShapePlan plan = ParameterShapePlan.Create(Model());
        NeuronBounds bounds = DescribeNeuronBounds<OptimizerStatePolicy>(plan);
        NeuronResetGenerationLedger ledger = NeuronResetGenerationLedger.CreateRoot(
            OptimizerFacadeTestContext.InitializationSha256
        );

        // When: The last neuron inside both bounds is advanced.
        NeuronResetGenerationLedger advanced = ledger.Advance(plan, [new NeuronCoordinate(0, 2)]);

        // Then: The bounds are the plan's block count and width, and the last neuron advances once.
        Assert.Equal(new NeuronBounds(BlockCount: 1, IntermediateWidth: 3), bounds);
        Assert.Equal(1, advanced.GetGenerationOrZero(new NeuronCoordinate(0, 2)));
    }

    // The neuron bounds are a shared default of IOptimizerEngineBindings, reached through the policy
    // the way the neuron reset ledger reaches them.
    private static NeuronBounds DescribeNeuronBounds<TPolicy>(ParameterShapePlan plan)
        where TPolicy : struct, INeuronResetGenerationLedgerPolicy<ParameterShapePlan>
    {
        return TPolicy.DescribeNeuronBounds(plan);
    }

    /// <summary>Verifies a selection on either Optimized neuron bound is refused with its own reason.</summary>
    /// <param name="blockNumber">The selected residual block.</param>
    /// <param name="intermediateIndex">The selected intermediate neuron.</param>
    /// <param name="expectedMessage">The refusal for the bound the selection reaches.</param>
    [Theory]
    [InlineData(1, 0, "block_number is outside the authenticated plan bound.", Label = "block-at-block-count")]
    [InlineData(
        0,
        3,
        "intermediate_index is outside the authenticated plan bound.",
        Label = "neuron-at-intermediate-width"
    )]
    public void ShouldRefuseTheSelectionWhenItReachesAnOptimizedBound(
        int blockNumber,
        int intermediateIndex,
        string expectedMessage
    )
    {
        // Given: A root ledger under the one-block, three-neuron plan.
        ParameterShapePlan plan = ParameterShapePlan.Create(Model());
        NeuronResetGenerationLedger ledger = NeuronResetGenerationLedger.CreateRoot(
            OptimizerFacadeTestContext.InitializationSha256
        );

        // When: A coordinate equal to one bound is advanced.
        OptimizerException refusal = Assert.Throws<OptimizerException>(() =>
            ledger.Advance(plan, [new NeuronCoordinate(blockNumber, intermediateIndex)])
        );

        // Then: The refusal names the bound that was reached.
        Assert.Equal(expectedMessage, refusal.Message);
    }

    private static NeuronResetRequest ResetRequest(
        ParameterShapePlan parameterPlan,
        OptimizerTestParameterSource source,
        OptimizerState state,
        IReadOnlyList<NeuronCoordinate> selectedCoordinates
    )
    {
        NeuronResetGenerationLedger ledger = NeuronResetGenerationLedger.CreateRoot(
            OptimizerFacadeTestContext.InitializationSha256
        );
        byte[] payload = NeuronResetGenerationLedgerCodec.Encode(parameterPlan, ledger);
        return new NeuronResetRequest(
            source,
            state,
            NeuronResetMaterialContract.ConfigurationIdentity,
            OptimizerFacadeTestContext.ConfigurationSha256,
            source.GenerationId,
            "0x0000000000000123",
            selectedCoordinates,
            payload,
            NeuronResetGenerationLedgerCodec.Hash(payload),
            OptimizerFacadeTestContext.InitializationSha256,
            OptimizerFacadeTestContext.ActionSha256,
            policyIdentitySha256: null,
            NeuronResetMaterialContract.PrngSemanticsId
        );
    }
}

/// <summary>Verifies reset candidate joins reject coherent but foreign artifact members.</summary>
public sealed class WhenOptimizedResetCandidateMembersDisagree
{
    /// <summary>Verifies byte, generation, provenance, and slice substitutions cannot be adopted.</summary>
    /// <param name="mutation">The otherwise valid member changed after one real reset.</param>
    /// <param name="expectedMessage">The refusal of the check the row is named for.</param>
    [Theory]
    [InlineData(
        "ledger-bytes",
        "Reset candidate ledger value, bytes, and SHA-256 disagree.",
        Label = "ledger-byte-tamper"
    )]
    [InlineData(
        "event-bytes",
        "Reset candidate event value, bytes, and SHA-256 disagree.",
        Label = "event-byte-tamper"
    )]
    [InlineData("post-generation", IdentitiesDisagree, Label = "foreign-post-generation")]
    [InlineData("pre-generation", IdentitiesDisagree, Label = "foreign-pre-generation")]
    [InlineData("post-ledger", IdentitiesDisagree, Label = "foreign-post-ledger")]
    [InlineData("pre-ledger", IdentitiesDisagree, Label = "foreign-pre-ledger")]
    [InlineData("variant", IdentitiesDisagree, Label = "foreign-optimizer-variant")]
    [InlineData("lineage", ProvenanceDisagrees, Label = "foreign-initialization-lineage")]
    [InlineData("action", ProvenanceDisagrees, Label = "foreign-action")]
    [InlineData("policy", ProvenanceDisagrees, Label = "foreign-policy")]
    [InlineData("seed", ProvenanceDisagrees, Label = "foreign-parameter-seed")]
    [InlineData("slice-coordinate", SliceDisagrees, Label = "foreign-selected-coordinate")]
    [InlineData("slice-cohort", SliceDisagrees, Label = "foreign-selected-cohort")]
    [InlineData("slice-generation", SliceDisagrees, Label = "foreign-reset-generation")]
    public void ShouldPreserveValidCandidateWhenOneCompositeMemberIsSubstituted(string mutation, string expectedMessage)
    {
        // Given: One real reset whose private parameters, state, ledger, and event all agree.
        ParameterShapePlan plan = ParameterShapePlan.Create(Model());
        OptimizerConfiguration optimizer = OptimizerFacadeTestContext.Optimizer();
        OptimizerTestParameterSource source = new(plan, InitialGeneration, initialValue: 1.0F);
        OptimizerState state = OptimizerStateFactory.Create(optimizer, plan, source);
        NeuronResetRequest request = OptimizerFacadeTestContext.ResetRequest(plan, source, state, ConfigurationSha256);
        NeuronResetCandidate valid = NeuronResetOperation.Apply(
            plan,
            optimizer,
            ConfigurationSha256,
            request,
            new OptimizerTestResetProvider(plan),
            new OptimizerTestParameterTransaction(plan, source)
        );
        byte[] originalLedger = valid.GenerationLedgerPayload.ToArray();
        byte[] originalEvent = valid.EventPayload.ToArray();
        byte[] ledgerBytes = (byte[])originalLedger.Clone();
        // A substituted member is re-bound into the event's post-generation, and the next parameters and
        // state carry that generation, so only the join the row is named for can refuse. The
        // post-generation row instead keeps the event and moves the next parameters and state.
        bool bytesOnly = mutation is "ledger-bytes" or "event-bytes";
        NeuronResetEvent replacement =
            bytesOnly || mutation == "post-generation"
                ? valid.ResetEvent
                : NeuronResetEventFactory.BindPostGeneration(SubstituteEvent(valid.ResetEvent, mutation));
        OptimizerParameterGenerationId nextGeneration = OptimizerParameterGenerationId.Parse(
            mutation == "post-generation"
                ? Different(valid.ResetEvent.PostParameterGenerationId)
                : replacement.PostParameterGenerationId
        );
        IOptimizerParameterSource nextParameters = bytesOnly
            ? valid.ParameterSource
            : new RegeneratedParameterSource(valid.ParameterSource, nextGeneration);
        OptimizerState nextState = bytesOnly
            ? valid.OptimizerState
            : OptimizerState.CreateAuthenticated(
                valid.OptimizerState.Payload,
                valid.OptimizerState.CohortAges,
                nextGeneration
            );
        byte[] eventBytes = NeuronResetEventCodec.Encode(replacement);
        string eventDigest = NeuronResetEventCodec.Hash(eventBytes);
        if (mutation == "ledger-bytes")
        {
            ledgerBytes[^1] ^= 1;
        }
        if (mutation == "event-bytes")
        {
            eventBytes[^1] ^= 1;
        }

        // When: The candidate boundary joins the foreign member with unchanged peer authorities.
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            new NeuronResetCandidate(
                plan,
                request,
                nextParameters,
                nextState,
                valid.GenerationLedger,
                ledgerBytes,
                valid.GenerationLedgerSha256,
                replacement,
                eventBytes,
                eventDigest
            )
        );
        Assert.Equal(expectedMessage, error.Message);

        // Then: Neither the previous generation nor the already valid private candidate is changed.
        Assert.Equal(originalLedger, valid.GenerationLedgerPayload.ToArray());
        Assert.Equal(originalEvent, valid.EventPayload.ToArray());
        Assert.Equal(valid.ParameterSource.GenerationId, valid.OptimizerState.ParameterGenerationId);
        Assert.Equal(InitialGeneration, source.GenerationId.Value);
        Assert.Equal(0UL, state.CohortAges.UpdateCount);
        Assert.All(source.Snapshot(), values => Assert.All(values, value => Assert.Equal(1.0F, value)));
    }

    private static NeuronResetEvent SubstituteEvent(NeuronResetEvent source, string mutation)
    {
        NeuronResetEventSlice slice = source.SelectedSlices[0];
        NeuronResetEventSlice[] slices =
        [
            new NeuronResetEventSlice(
                slice.BlockNumber,
                mutation == "slice-coordinate" ? slice.IntermediateIndex + 1 : slice.IntermediateIndex,
                mutation == "slice-cohort" ? slice.UpdateCohortOrdinal + 1 : slice.UpdateCohortOrdinal,
                mutation == "slice-generation" ? slice.NeuronResetGeneration + 1 : slice.NeuronResetGeneration,
                slice.UpProjectionRowSha256,
                slice.GateProjectionRowSha256,
                slice.DownProjectionColumnSha256
            ),
        ];
        return new NeuronResetEvent(
            mutation == "action" ? Different(source.ActionIdentitySha256) : source.ActionIdentitySha256,
            mutation == "lineage"
                ? Different(source.InitializationEventIdentitySha256)
                : source.InitializationEventIdentitySha256,
            mutation == "policy" ? ActionSha256 : source.PolicyIdentitySha256,
            mutation == "seed" ? "0x0000000000000124" : source.ParameterSeed,
            mutation == "variant" ? OptimizerVariant.HybridBlockwiseAdamW8Bit : source.OptimizerVariant,
            slices,
            mutation == "pre-generation" ? Different(source.PreParameterGenerationId) : source.PreParameterGenerationId,
            mutation == "post-generation"
                ? Different(source.PostParameterGenerationId)
                : source.PostParameterGenerationId,
            mutation == "pre-ledger"
                ? Different(source.PreNeuronResetGenerationLedgerSha256)
                : source.PreNeuronResetGenerationLedgerSha256,
            mutation == "post-ledger"
                ? Different(source.PostNeuronResetGenerationLedgerSha256)
                : source.PostNeuronResetGenerationLedgerSha256
        );
    }

    private const string IdentitiesDisagree =
        "Reset candidate parameter, state, ledger, and event identities disagree.";
    private const string ProvenanceDisagrees = "Reset candidate ledger, request, and event provenance disagree.";
    private const string SliceDisagrees = "Reset candidate event slice disagrees with its request, plan, or ledger.";

    private static string Different(string digest)
    {
        return (digest[0] == '0' ? '1' : '0') + digest[1..];
    }
}
