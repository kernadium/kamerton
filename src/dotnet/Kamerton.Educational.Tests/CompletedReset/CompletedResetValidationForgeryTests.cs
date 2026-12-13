using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Diagnostics.CompletedReset;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.CompletedReset;
using Kamerton.Educational.Runner.Neurons;
using Kamerton.Educational.Runner.Strict;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.Diagnostic;
using Kamerton.Educational.Tests.Neurons.ResetOperations;
using Kamerton.Educational.Tests.TrainingState;
using Kamerton.OptimizerSupport.Reset;
using Xunit;
using Rule = Kamerton.Contracts.V1.Diagnostics.CompletedResetValidationRule;

namespace Kamerton.Educational.Tests.CompletedReset;

/// <summary>Negative control for self-consistent but non-PRNG reset evidence.</summary>
public sealed class CompletedResetValidationForgeryTests
{
    /// <summary>Proves matching post-image/event hashes cannot replace deterministic replay.</summary>
    [Fact]
    public void ShouldRefuseSelfConsistentPostImageWhenItDiffersFromPrngReplay()
    {
        // Given: A real reset followed by a forged selected value and matching event hash.
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        EducationalTrainingSnapshot before = fixture.State.Snapshot;
        EducationalTrainingSnapshot actualAfter = fixture.State.ResetNeurons(
            [new NeuronCoordinate(0, 1)],
            NeuronResetOperationTestData.ActionIdentity,
            NeuronResetOperationTestData.PolicyIdentity,
            new NeuronResetMaterialProvider(
                fixture.Operation.Configuration,
                fixture.Operation.InitializationRecord,
                StrictNormalMathProviderAdmission.AssessExecutionEnvironment()
            )
        );
        EducationalTrainingSnapshot forgedAfter = ForgeSelectedValue(fixture.Operation, actualAfter);
        _ = Assert.IsType<NeuronResetEvent>(forgedAfter.LastResetEvent);

        // When: Exact completed-reset validation independently replays the registered PRNG route.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            CompletedResetValidationOperation.ValidateCompletedReset(
                EducationalCompletedResetValidation.CreateRequest(
                    fixture.Operation.Configuration,
                    DiagnosticOperationTestData.Plan(fixture.Operation, [new NeuronCoordinate(0, 1)]),
                    NeuronResetOperationTestData.ActionIdentity,
                    before,
                    forgedAfter
                )
            )
        );

        // Then: Event/post-image self-consistency is insufficient without deterministic material.
        Assert.Equal(CompletedResetValidationRule.MaterialReplay, error.CompletedResetRule);
        Assert.Contains("replay", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Proves a replay adapter cannot echo an event digest over different slice bytes.</summary>
    [Fact]
    public void ShouldRefuseReplayedSliceWhenItsBytesDoNotMatchTheEventDigest()
    {
        // Given: A self-consistent forged post-image plus an adapter replaying those forged bytes.
        TrainingStateFixture fixture = TrainingStateTestData.Create();
        EducationalTrainingSnapshot before = fixture.State.Snapshot;
        EducationalTrainingSnapshot after = fixture.State.ResetNeurons(
            [new NeuronCoordinate(0, 1)],
            NeuronResetOperationTestData.ActionIdentity,
            NeuronResetOperationTestData.PolicyIdentity,
            new NeuronResetMaterialProvider(
                fixture.Operation.Configuration,
                fixture.Operation.InitializationRecord,
                StrictNormalMathProviderAdmission.AssessExecutionEnvironment()
            )
        );
        EducationalTrainingSnapshot forgedAfter = ForgeSelectedValue(
            fixture.Operation,
            after,
            bindEventSliceToForgedValue: false
        );
        CompletedResetValidationRequest valid = EducationalCompletedResetValidation.CreateRequest(
            fixture.Operation.Configuration,
            DiagnosticOperationTestData.Plan(fixture.Operation, [new NeuronCoordinate(0, 1)]),
            NeuronResetOperationTestData.ActionIdentity,
            before,
            forgedAfter
        );
        CompletedResetValidationRequest forged = valid with
        {
            MaterialReplay = new AlteredFirstSliceMaterialReplay(
                valid.MaterialReplay,
                AlteredFirstSliceMaterialReplay.WithChangedUpProjectionValue
            ),
        };

        // When: The adapter supplies an ordinary payload hash and a matching forged post-image.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            CompletedResetValidationOperation.ValidateCompletedReset(forged)
        );

        // Then: Diagnostics recomputes the domain-separated event-slice digest from the bytes.
        Assert.Equal(CompletedResetValidationRule.MaterialReplay, error.CompletedResetRule);
        Assert.Contains("slice digest", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>A replayed slice must echo each of the event's own digests, not only carry matching bytes.</summary>
    [Theory]
    [InlineData("up_projection", Label = "up_projection")]
    [InlineData("gate_projection", Label = "gate_projection")]
    [InlineData("down_projection", Label = "down_projection")]
    public void ShouldRefuseReplayedSliceWhenItsEventBindingDigestDiffersFromTheEvent(string projection)
    {
        // Given: A genuine reset whose replayed slice bytes are right but whose echoed digest for one projection is
        // not.
        CompletedResetValidationRequest valid = CompletedResetMutationTestData.CreateRequest("valid");
        CompletedResetValidationRequest forged = valid with
        {
            MaterialReplay = new AlteredFirstSliceMaterialReplay(valid.MaterialReplay, slice =>
                AlteredFirstSliceMaterialReplay.WithDifferentEventDigest(slice, projection)
            ),
        };

        // When: The validator authenticates the replayed slice against the completed event.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            CompletedResetValidationOperation.ValidateCompletedReset(forged)
        );

        // Then: The slice is refused as a material replay that does not bind the event.
        Assert.Equal(CompletedResetValidationRule.MaterialReplay, error.CompletedResetRule);
        Assert.Contains("does not bind the completed event", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Proves every authenticated one-leaf mutation reaches its stable typed rule.</summary>
    [Theory]
    [InlineData(
        "input_authentication",
        (int)Rule.InputAuthentication,
        "diagnostics.completed_reset.input_authentication",
        Label = "input_authentication"
    )]
    [InlineData(
        "snapshot_authority_variant",
        (int)Rule.SnapshotAuthority,
        "diagnostics.completed_reset.snapshot_authority",
        Label = "snapshot_authority_variant"
    )]
    [InlineData(
        "snapshot_inventory_name",
        (int)Rule.SnapshotInventory,
        "diagnostics.completed_reset.snapshot_inventory",
        Label = "snapshot_inventory_name"
    )]
    [InlineData(
        "snapshot_representation",
        (int)Rule.SnapshotRepresentation,
        "diagnostics.completed_reset.snapshot_representation",
        Label = "snapshot_representation"
    )]
    [InlineData(
        "snapshot_payload_extent",
        (int)Rule.SnapshotPayload,
        "diagnostics.completed_reset.snapshot_payload",
        Label = "snapshot_payload_extent"
    )]
    [InlineData(
        "snapshot_finite_domain",
        (int)Rule.SnapshotFiniteDomain,
        "diagnostics.completed_reset.snapshot_finite_domain",
        Label = "snapshot_finite_domain"
    )]
    [InlineData(
        "snapshot_payload_digest",
        (int)Rule.SnapshotPayload,
        "diagnostics.completed_reset.snapshot_payload",
        Label = "snapshot_payload_digest"
    )]
    [InlineData(
        "ledger_domain",
        (int)Rule.LedgerDomain,
        "diagnostics.completed_reset.ledger_domain",
        Label = "ledger_domain"
    )]
    [InlineData(
        "event_plan_binding",
        (int)Rule.EventPlanBinding,
        "diagnostics.completed_reset.event_plan_binding",
        Label = "event_plan_binding"
    )]
    [InlineData(
        "event_generation_binding",
        (int)Rule.EventGenerationBinding,
        "diagnostics.completed_reset.event_generation_binding",
        Label = "event_generation_binding"
    )]
    [InlineData(
        "event_slice_inventory",
        (int)Rule.EventSliceInventory,
        "diagnostics.completed_reset.event_slice_inventory",
        Label = "event_slice_inventory"
    )]
    [InlineData(
        "event_slice_digest",
        (int)Rule.EventSliceDigest,
        "diagnostics.completed_reset.event_slice_digest",
        Label = "event_slice_digest"
    )]
    [InlineData(
        "ledger_advance",
        (int)Rule.LedgerAdvance,
        "diagnostics.completed_reset.ledger_advance",
        Label = "ledger_advance"
    )]
    [InlineData(
        "event_cohort_binding",
        (int)Rule.EventCohortBinding,
        "diagnostics.completed_reset.event_cohort_binding",
        Label = "event_cohort_binding"
    )]
    [InlineData(
        "material_replay",
        (int)Rule.MaterialReplay,
        "diagnostics.completed_reset.material_replay",
        Label = "material_replay"
    )]
    public void ShouldRefuseCompletedResetWhenAuthenticatedRuleInputIsMutated(
        string mutation,
        int expectedRuleValue,
        string expectedErrorId
    )
    {
        // Given: One admitted real reset with exactly one authenticated semantic leaf mutated.
        CompletedResetValidationRequest valid = CompletedResetMutationTestData.CreateRequest("valid");
        CompletedResetValidationRule expectedRule = (CompletedResetValidationRule)expectedRuleValue;
        CompletedResetValidationRequest request = CompletedResetValidationForgeryTestData.Mutate(valid, mutation);

        // When: The validator authenticates the primitive schema before postcondition replay.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            CompletedResetValidationOperation.ValidateCompletedReset(request)
        );

        // Then: The intended stable enum and literal protocol ErrorId identify the refusal.
        Assert.Equal(expectedRule, error.CompletedResetRule);
        Assert.Equal(expectedErrorId, error.ErrorId);
    }

    private static EducationalTrainingSnapshot ForgeSelectedValue(
        NeuronResetOperationFixture fixture,
        EducationalTrainingSnapshot actualAfter,
        bool bindEventSliceToForgedValue = true
    )
    {
        ParameterRegistryEntry[] entries = new ParameterRegistryEntry[fixture.Plan.Count];
        int upIndex = FindUpProjection(fixture.Plan);
        for (int parameterIndex = 0; parameterIndex < entries.Length; parameterIndex++)
        {
            entries[parameterIndex] = actualAfter.Parameters[parameterIndex];
        }

        ParameterRegistryEntry actualUp = entries[upIndex];
        float[] forgedValues = actualUp.Tensor.GetReadOnlyStorage<float>().ToArray();
        int width = checked((int)actualUp.Tensor.Shape[1]);
        int rowStart = width;
        forgedValues[rowStart] += 1.0F;
        entries[upIndex] = new ParameterRegistryEntry(
            actualUp.Name,
            TensorView.AdmitContiguous(forgedValues, actualUp.Tensor.Shape, ElementDType.Binary32)
        );
        ParameterRegistry forgedParameters = ParameterRegistry.CreateUpdated(entries);
        OptimizerState forgedOptimizer = OptimizerState.CreateAuthenticated(
            actualAfter.OptimizerState.Payload,
            actualAfter.OptimizerState.CohortAges,
            OptimizerParameterGenerationId.Parse(forgedParameters.ParameterGenerationId.Value)
        );
        NeuronResetEvent actualEvent = Assert.IsType<NeuronResetEvent>(actualAfter.LastResetEvent);
        NeuronResetEventSlice actualSlice = Assert.Single(actualEvent.SelectedSlices);
        string forgedUpSha256 = bindEventSliceToForgedValue
            ? NeuronResetSliceDigest.Hash(actualUp.Name, forgedValues.AsSpan(rowStart, width))
            : actualSlice.UpProjectionRowSha256;
        NeuronResetEventSlice forgedSlice = new(
            actualSlice.BlockNumber,
            actualSlice.IntermediateIndex,
            actualSlice.UpdateCohortOrdinal,
            actualSlice.NeuronResetGeneration,
            forgedUpSha256,
            actualSlice.GateProjectionRowSha256,
            actualSlice.DownProjectionColumnSha256
        );
        NeuronResetEvent forgedEvent = new(
            actualEvent.ActionIdentitySha256,
            actualEvent.InitializationEventIdentitySha256,
            actualEvent.PolicyIdentitySha256,
            actualEvent.ParameterSeed,
            actualEvent.OptimizerVariant,
            [forgedSlice],
            actualEvent.PreParameterGenerationId,
            forgedParameters.ParameterGenerationId.Value,
            actualEvent.PreNeuronResetGenerationLedgerSha256,
            actualEvent.PostNeuronResetGenerationLedgerSha256
        );
        byte[] eventPayload = NeuronResetEventCodec.Encode(forgedEvent);
        return EducationalTrainingSnapshot.CreateAuthenticated(
            fixture.Plan,
            fixture.Optimizer,
            forgedParameters,
            forgedOptimizer,
            actualAfter.InitializationRecord,
            actualAfter.SourceConfigurationSha256,
            actualAfter.GenerationLedger,
            actualAfter.GenerationLedgerPayload,
            actualAfter.GenerationLedgerSha256,
            forgedEvent,
            eventPayload,
            NeuronResetEventCodec.Hash(eventPayload)
        );
    }

    private static int FindUpProjection(ParameterShapePlan plan)
    {
        for (int parameterIndex = 0; parameterIndex < plan.Count; parameterIndex++)
        {
            if (plan[parameterIndex].GraphRole == GraphParameterRole.BlockUpProjectionWeight)
            {
                return parameterIndex;
            }
        }

        throw new InvalidOperationException("Test graph has no up-projection parameter.");
    }
}

/// <summary>Replays the genuine material, then alters its first slice the way a forging adapter would.</summary>
internal sealed class AlteredFirstSliceMaterialReplay : ICompletedResetMaterialReplay
{
    private readonly ICompletedResetMaterialReplay inner;
    private readonly Func<CompletedResetMaterialSlice, CompletedResetMaterialSlice> alter;

    internal AlteredFirstSliceMaterialReplay(
        ICompletedResetMaterialReplay inner,
        Func<CompletedResetMaterialSlice, CompletedResetMaterialSlice> alter
    )
    {
        this.inner = inner ?? throw new ArgumentNullException(nameof(inner));
        this.alter = alter ?? throw new ArgumentNullException(nameof(alter));
    }

    public IReadOnlyList<CompletedResetMaterialSlice> Replay(CompletedResetMaterialReplayRequest request)
    {
        CompletedResetMaterialSlice[] slices = [.. inner.Replay(request)];
        slices[0] = alter(slices[0]);
        return slices;
    }

    /// <summary>The first slice with one up-projection value changed and its payload digest recomputed.</summary>
    internal static CompletedResetMaterialSlice WithChangedUpProjectionValue(CompletedResetMaterialSlice slice)
    {
        int[] bits = [.. slice.UpProjectionRow.Bits];
        bits[0] = BitConverter.SingleToInt32Bits(BitConverter.Int32BitsToSingle(bits[0]) + 1.0F);
        return slice with
        {
            UpProjectionRow = new CompletedResetBinary32Payload(
                bits,
                CompletedResetValidationPrimitives.HashBinary32(bits)
            ),
        };
    }

    /// <summary>The slice with a different digest in place of the event-binding digest of one projection.</summary>
    internal static CompletedResetMaterialSlice WithDifferentEventDigest(
        CompletedResetMaterialSlice slice,
        string projection
    )
    {
        string different = new('0', 64);
        return projection switch
        {
            "up_projection" => slice with { UpProjectionEventSha256 = different },
            "gate_projection" => slice with { GateProjectionEventSha256 = different },
            "down_projection" => slice with { DownProjectionEventSha256 = different },
            _ => throw new ArgumentOutOfRangeException(nameof(projection), projection, "Unknown projection."),
        };
    }
}
