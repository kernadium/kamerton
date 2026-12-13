using System;
using System.IO;
using System.Linq;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics;
using Kamerton.Diagnostics.CompletedReset;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Engine.State;
using Kamerton.Optimized.Tests.CompletedReset;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Optimized.Tests.Diagnostic;

/// <summary>Verifies dotnet_optimized engine-state and diagnostics facade operations.</summary>
public sealed class WhenEngineStateFacadeOperationsRun
{
    /// <summary>Verifies dump_state and load_state preserve exact canonical parameter bytes.</summary>
    [Fact]
    public void ShouldRoundTripIndependentRegistryWhenCheckpointIsAuthenticated()
    {
        // Given: One immutable optimized parameter registry and a private artifact stage.
        ConfigurationRecord configuration = EngineDiagnosticsFacadeTestContext.Configuration();
        OptimizedParameterRegistry parameters = EngineDiagnosticsFacadeTestContext.Parameters(configuration);
        using EngineStateMemoryStage firstStage = new();

        // When: dump_state and load_state traverse the authenticated TensorPack boundary.
        EngineStateArtifact artifact = EngineStateOperations.DumpState(
            new EngineStateDumpRequest(configuration, parameters, firstStage)
        );
        EngineStateLoadResult loaded = EngineStateOperations.LoadState(
            new EngineStateLoadRequest(
                configuration,
                new MemoryStream(firstStage.PublishedBytes, writable: false),
                artifact
            )
        );
        using EngineStateMemoryStage secondStage = new();
        EngineStateArtifact replay = EngineStateOperations.DumpState(
            new EngineStateDumpRequest(configuration, loaded.Parameters, secondStage)
        );

        // Then: Bytes and derived generation agree while loaded storage remains independent.
        Assert.Equal(firstStage.PublishedBytes, secondStage.PublishedBytes);
        Assert.Equal(artifact, replay);
        Assert.Equal(parameters.ParameterGenerationId, loaded.Parameters.ParameterGenerationId);
        Assert.NotSame(parameters, loaded.Parameters);
        Assert.NotEqual(
            parameters[0].Tensor.Descriptor.StorageIdentity,
            loaded.Parameters[0].Tensor.Descriptor.StorageIdentity
        );
    }

    /// <summary>
    /// Verifies private load_state preserves persisted generation separately from recomputed content.
    /// </summary>
    [Fact]
    public void ShouldRetainIndependentFingerprintWhenDeclaredTransactionGenerationDiffersFromContent()
    {
        // Given: Canonical bytes paired with a different valid generation identity.
        ConfigurationRecord configuration = EngineDiagnosticsFacadeTestContext.Configuration();
        using EngineStateMemoryStage stage = new();
        EngineStateArtifact artifact = EngineStateOperations.DumpState(
            new EngineStateDumpRequest(
                configuration,
                EngineDiagnosticsFacadeTestContext.Parameters(configuration),
                stage
            )
        );
        EngineStateArtifact persistedArtifact = artifact with
        {
            ParameterGenerationId = ParameterGenerationId.Parse(new string('0', 64)),
        };

        // When: load_state authenticates bytes and retains the supplied private transaction authority.
        EngineStateLoadResult loaded = EngineStateOperations.LoadState(
            new EngineStateLoadRequest(
                configuration,
                new MemoryStream(stage.PublishedBytes, writable: false),
                persistedArtifact
            )
        );
        using EngineStateMemoryStage replay = new();
        _ = EngineStateOperations.DumpState(new EngineStateDumpRequest(configuration, loaded.Parameters, replay));

        // Then: Exact content is independent of persisted authority, which still needs the runner's optimizer join.
        Assert.Equal(persistedArtifact.ParameterGenerationId, loaded.Parameters.ParameterGenerationId);
        Assert.Equal(artifact.ParameterGenerationId, loaded.Parameters.Fingerprint);
        Assert.NotEqual(loaded.Parameters.ParameterGenerationId, loaded.Parameters.Fingerprint);
        Assert.Equal(stage.PublishedBytes, replay.PublishedBytes);
    }
}

/// <summary>Verifies streamed binary32 checkpoint payloads preserve their exact lane bits.</summary>
public sealed class WhenEngineStateBinary32PayloadIsDecoded
{
    /// <summary>Verifies every possible split between two lanes preserves little-endian bits.</summary>
    [Theory]
    [InlineData(1, Label = "after-byte-1")]
    [InlineData(2, Label = "after-byte-2")]
    [InlineData(3, Label = "after-byte-3")]
    [InlineData(4, Label = "after-byte-4")]
    [InlineData(5, Label = "after-byte-5")]
    [InlineData(6, Label = "after-byte-6")]
    [InlineData(7, Label = "after-byte-7")]
    public void ShouldPreserveExactBitsWhenWriteIsSplitAtByteBoundary(int splitByteCount)
    {
        // Given: Two literal little-endian lanes with NaN payload and negative subnormal bits.
        byte[] payload = [0x45, 0x23, 0xC1, 0x7F, 0x01, 0x00, 0x00, 0x80];
        float[] destination = new float[2];

        // When: The payload is split at one of its seven internal byte boundaries.
        using (TensorPackBinary32WriteStream stream = new(destination, (ulong)payload.Length, "Engine-state"))
        {
            stream.Write(payload, 0, splitByteCount);
            stream.Write(payload, splitByteCount, payload.Length - splitByteCount);
            Assert.Equal(payload.Length, stream.Position);
        }

        // Then: Both lanes retain their exact bit patterns independently of the split.
        Assert.Equal(0x7FC1_2345U, BitConverter.SingleToUInt32Bits(destination[0]));
        Assert.Equal(0x8000_0001U, BitConverter.SingleToUInt32Bits(destination[1]));
    }

    /// <summary>Verifies one write can complete a carry, decode bulk, and start another carry.</summary>
    [Fact]
    public void ShouldPreserveEveryLaneWhenBulkWriteSpansPartialBoundaries()
    {
        // Given: Nine bytes spanning two complete lanes and one sentinel-backed partial lane.
        byte[] payload = [0x78, 0x56, 0x34, 0x12, 0xEF, 0xCD, 0xAB, 0x90, 0x42];
        float[] destination =
        [
            BitConverter.UInt32BitsToSingle(0xAABB_CCDDU),
            BitConverter.UInt32BitsToSingle(0x1122_3344U),
            BitConverter.UInt32BitsToSingle(0x5566_7788U),
        ];

        // When: The second write finishes lane zero, decodes lane one, and starts lane two.
        using (TensorPackBinary32WriteStream stream = new(destination, (ulong)payload.Length, "Engine-state"))
        {
            stream.Write(payload, 0, 1);
            stream.Write(payload, 1, 8);
        }

        // Then: Complete bits are exact and the undeclared high tail bytes remain unchanged.
        Assert.Equal(0x1234_5678U, BitConverter.SingleToUInt32Bits(destination[0]));
        Assert.Equal(0x90AB_CDEFU, BitConverter.SingleToUInt32Bits(destination[1]));
        Assert.Equal(0x5566_7742U, BitConverter.SingleToUInt32Bits(destination[2]));
    }

    /// <summary>Verifies one complete bulk chunk decodes every lane and closes normally.</summary>
    [Fact]
    public void ShouldDecodeEveryLaneWhenCompleteBulkChunkIsWritten()
    {
        // Given: Four complete literal little-endian lanes spanning finite and nonfinite bits.
        byte[] payload =
        [
            0x00,
            0x00,
            0x80,
            0x3F,
            0x00,
            0x00,
            0x80,
            0xBF,
            0x00,
            0x00,
            0x80,
            0x7F,
            0x00,
            0x00,
            0x80,
            0xFF,
        ];
        float[] destination = new float[4];
        TensorPackBinary32WriteStream stream = new(destination, (ulong)payload.Length, "Engine-state");

        // When: One write supplies only complete binary32 lanes and the stream completes.
        stream.Write(payload.AsSpan());
        stream.Dispose();

        // Then: Every direct lane store is exact and completion closes the stream.
        Assert.Equal(0x3F80_0000U, BitConverter.SingleToUInt32Bits(destination[0]));
        Assert.Equal(0xBF80_0000U, BitConverter.SingleToUInt32Bits(destination[1]));
        Assert.Equal(0x7F80_0000U, BitConverter.SingleToUInt32Bits(destination[2]));
        Assert.Equal(0xFF80_0000U, BitConverter.SingleToUInt32Bits(destination[3]));
        Assert.False(stream.CanWrite);
        Assert.Throws<ObjectDisposedException>(() => stream.Write([], 0, 0));
    }

    /// <summary>Verifies an overrun rejects the whole write without disturbing partial state.</summary>
    [Fact]
    public void ShouldRejectWholeWriteWhenPayloadWouldOverrunDeclaredExtent()
    {
        // Given: One lane with its first byte retained across a write boundary.
        byte[] payload = [0x78, 0x56, 0x34, 0x12];
        float[] destination = [BitConverter.UInt32BitsToSingle(0xAABB_CCDDU)];

        // When: A four-byte write is attempted with only three declared bytes remaining.
        using (TensorPackBinary32WriteStream stream = new(destination, (ulong)payload.Length, "Engine-state"))
        {
            stream.Write(payload, 0, 1);
            uint bitsBeforeOverrun = BitConverter.SingleToUInt32Bits(destination[0]);
            IOException error = Assert.Throws<IOException>(() => stream.Write([0xAA, 0xBB, 0xCC, 0xDD], 0, 4));

            // Then: The failed write changes neither position nor the retained partial lane.
            Assert.Contains("exceeds", error.Message, StringComparison.Ordinal);
            Assert.Equal(1, stream.Position);
            Assert.Equal(bitsBeforeOverrun, BitConverter.SingleToUInt32Bits(destination[0]));
            stream.Write(payload, 1, 3);
        }

        Assert.Equal(0x1234_5678U, BitConverter.SingleToUInt32Bits(destination[0]));
    }

    /// <summary>Verifies disposal refuses an underrun once and leaves the stream closed.</summary>
    [Fact]
    public void ShouldRemainClosedWhenDisposalDetectsPayloadUnderrun()
    {
        // Given: Three low lane bytes against a declared four-byte extent.
        float[] destination = [BitConverter.UInt32BitsToSingle(0xAABB_CCDDU)];
        TensorPackBinary32WriteStream stream = new(destination, sizeof(float), "Engine-state");
        stream.Write([0x11, 0x22, 0x33], 0, 3);

        // When: Disposal checks completion before the last declared byte arrives.
        IOException error = Assert.Throws<IOException>(stream.Dispose);

        // Then: The underrun is exact, partial bits match prior behavior, and writes stay closed.
        Assert.Contains("ended before", error.Message, StringComparison.Ordinal);
        Assert.Equal(0xAA33_2211U, BitConverter.SingleToUInt32Bits(destination[0]));
        Assert.False(stream.CanWrite);
        Assert.Throws<ObjectDisposedException>(() => stream.Write([0x44], 0, 1));
        stream.Dispose();
    }
}

/// <summary>Verifies substantive inspection, advisory planning, and completed-reset validation.</summary>
public sealed class WhenDiagnosticsFacadeOperationsRun
{
    /// <summary>Verifies complete runtime evidence evaluates every diagnostic formula family.</summary>
    [Fact]
    public void ShouldEvaluateCompleteEvidenceWhenTrainingSnapshotIsAuthenticated()
    {
        // Given: Complete engine and optimizer snapshots for a real hybrid-q8 training shape.
        DiagnosticInspectionRequest request = CompleteDiagnosticEvidence.CreateRequest();

        // When: inspect derives the full registered neuron, weight-block, and layer report.
        DiagnosticInspection inspection = DiagnosticInspectionOperation.Inspect(request);

        // Then: Only ineligible binary32 parameters lack q8 error, and known answers agree.
        Assert.All(inspection.Metrics, metric =>
        {
            if (metric.RawNumbers is null)
            {
                Assert.EndsWith(".quantization_error", metric.Field.FieldId.Value, StringComparison.Ordinal);
            }
        });
        DiagnosticMetric activation = Assert.Single(inspection.Metrics, metric =>
            metric.SubjectId == new DiagnosticSubjectId(DiagnosticLevel.PerNeuron, 0, 0)
            && metric.Field.FieldId.Value.EndsWith(".activation_statistics", StringComparison.Ordinal)
        );
        Assert.Equal(2.5, activation.RawNumbers!.Values[0].Number);
        DiagnosticMetric q8Error = Assert.Single(inspection.Metrics, metric =>
            metric.SubjectId == new DiagnosticSubjectId(DiagnosticLevel.PerWeightBlock, 0, 0)
            && metric.Field.FieldId.Value.EndsWith(".quantization_error", StringComparison.Ordinal)
        );
        Assert.Equal(DiagnosticEvidenceDisposition.Observed, q8Error.Disposition);
        Assert.Equal(0.0, Assert.Single(q8Error.RawNumbers!.Values).Number);
        Assert.Equal(DiagnosticProvenanceClass.EngineAndOptimizerSnapshots, q8Error.Provenance!.ProvenanceClass);
    }

    /// <summary>Verifies inspect emits complete typed cells from narrow snapshots.</summary>
    [Fact]
    public void ShouldEmitAuthenticatedCellsWhenRuntimeEvidenceIsUnavailable()
    {
        // Given: An authenticated configuration and a same-configuration read-only snapshot.
        AdmittedConfiguration configuration = EngineDiagnosticsFacadeTestContext.Admit(
            EngineDiagnosticsFacadeTestContext.Configuration()
        );

        // When: inspect evaluates every registered subject and field.
        DiagnosticInspection inspection = EngineDiagnosticsFacadeTestContext.Inspection(configuration);

        // Then: Every cell is explicit and identity-bound; only derivable shape cells are observed.
        Assert.Equal(75, inspection.Metrics.Count);
        Assert.Equal(
            72,
            inspection.Metrics.Count(metric => metric.Disposition == DiagnosticEvidenceDisposition.NoEvidence)
        );
        Assert.Equal(
            3,
            inspection.Metrics.Count(metric => metric.Disposition == DiagnosticEvidenceDisposition.Observed)
        );
        Assert.Equal(configuration.ConfigurationSha256, inspection.ConfigurationSha256);
        Assert.Equal(DiagnosticFieldRegistry.ContractId, inspection.RegistryVersion);
    }

    /// <summary>Verifies propose_reset_plan sorts and binds explicit caller policy output.</summary>
    [Fact]
    public void ShouldSortAdvisorySelectionsWhenExplicitPolicyChoosesNeurons()
    {
        // Given: A complete inspection and an unsorted explicit caller-owned policy.
        DiagnosticInspection inspection = EngineDiagnosticsFacadeTestContext.Inspection(
            EngineDiagnosticsFacadeTestContext.Admit(EngineDiagnosticsFacadeTestContext.Configuration())
        );
        FixedDiagnosticPolicy policy = new([new NeuronCoordinate(0, 2), new NeuronCoordinate(0, 0)]);

        // When: propose_reset_plan authenticates and canonicalizes policy output.
        DiagnosticResetPlan plan = DiagnosticResetPlanOperation.ProposeResetPlan(
            new DiagnosticResetPlanRequest(inspection, policy)
        );

        // Then: The advisory result is sorted and bound to its exact inspection.
        Assert.True(plan.AdvisoryOnly);
        Assert.Equal(inspection.InspectionIdentitySha256, plan.InspectionIdentitySha256);
        Assert.Equal([0, 2], plan.Selections.Select(value => value.IntermediateIndex));
    }

    /// <summary>Verifies validate_completed_reset emits no receipt from a missing snapshot.</summary>
    [Fact]
    public void ShouldRefuseTypedValidationWhenPreResetSnapshotIsMissing()
    {
        // Given: A valid advisory plan whose pre-reset snapshot port returns no candidate.
        AdmittedConfiguration configuration = EngineDiagnosticsFacadeTestContext.Admit(
            EngineDiagnosticsFacadeTestContext.Configuration()
        );
        DiagnosticInspection inspection = EngineDiagnosticsFacadeTestContext.Inspection(configuration);
        DiagnosticResetPlan plan = DiagnosticResetPlanOperation.ProposeResetPlan(
            new DiagnosticResetPlanRequest(inspection, new FixedDiagnosticPolicy([new NeuronCoordinate(0, 0)]))
        );
        CompletedResetValidationRequest request = new(
            configuration,
            plan,
            EngineDiagnosticsFacadeTestContext.ActionSha256,
            new MissingCompletedResetSnapshot(),
            new MissingCompletedResetSnapshot(),
            new UnexpectedCompletedResetMaterialReplay(),
            new UnexpectedCompletedResetQ8Replay()
        );

        // When: validate_completed_reset captures its immutable pre-state evidence.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            CompletedResetValidationOperation.ValidateCompletedReset(request)
        );

        // Then: It refuses with the typed snapshot rule and publishes no receipt.
        Assert.Equal(CompletedResetValidationRule.SnapshotAuthority, error.CompletedResetRule);
    }

    /// <summary>Verifies completed-reset validation binds every postcondition to real reset output.</summary>
    [Fact]
    public void ShouldIssueReceiptWhenCompletedResetMatchesIndependentSnapshots()
    {
        // Given: One actual dotnet_optimized reset viewed through independent immutable PRE and POST adapters.
        CompletedResetValidationScenario scenario = CompletedResetValidationTestContext.Create();

        // When: diagnostics authenticates event, material, parameters, moments, cohorts, and ledger.
        CompletedResetValidation receipt = CompletedResetValidationOperation.ValidateCompletedReset(scenario.Request);

        // Then: The positive receipt binds the exact committed generations and event identity.
        Assert.Equal(OptimizerFacadeTestContext.InitialGeneration, receipt.PreParameterGenerationId);
        Assert.Equal(scenario.Candidate.ParameterSource.GenerationId.Value, receipt.PostParameterGenerationId);
        Assert.Equal(scenario.Candidate.EventSha256, receipt.ResetEventSha256);
        Assert.Equal(1, receipt.ValidatedSelectionCount);
    }

    /// <summary>Verifies an ordinary payload hash cannot impersonate the event-slice digest.</summary>
    [Fact]
    public void ShouldRefuseMaterialWhenSelfHashedBitsDoNotMatchEventDigest()
    {
        // Given: A valid receipt and identical self-hashed forged bits in POST and replay.
        CompletedResetValidationScenario scenario = CompletedResetValidationTestContext.Create();
        CompletedResetValidation baseReceipt = CompletedResetValidationOperation.ValidateCompletedReset(
            scenario.Request
        );
        CompletedResetMaterialForgery forgery = CompletedResetMaterialForgeryTestData.Create(scenario.Request);

        // When: completed-reset validation authenticates deterministic material itself.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() =>
            CompletedResetValidationOperation.ValidateCompletedReset(forgery.Request)
        );

        // Then: Ordinary hashes agree, but the unchanged domain digest rejects the forgery.
        Assert.Equal(scenario.Candidate.EventSha256, baseReceipt.ResetEventSha256);
        Assert.Equal(forgery.PostSliceBits, forgery.ReplaySliceBits);
        Assert.Equal(
            forgery.PostParameterSha256,
            CompletedResetValidationPrimitives.HashBinary32(forgery.PostParameterBits)
        );
        Assert.Equal(
            forgery.ReplaySliceSha256,
            CompletedResetValidationPrimitives.HashBinary32(forgery.ReplaySliceBits)
        );
        Assert.Equal(
            scenario.Candidate.ResetEvent.SelectedSlices[0].UpProjectionRowSha256,
            forgery.EchoedEventSliceSha256
        );
        Assert.NotEqual(forgery.ForgedEventSliceSha256, forgery.EchoedEventSliceSha256);
        Assert.Equal(CompletedResetValidationRule.MaterialReplay, error.CompletedResetRule);
        Assert.Contains("slice digest", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Verifies completed-reset validation replays touched q8 moment blocks exactly.</summary>
    [Fact]
    public void ShouldIssueReceiptWhenCompletedHybridQ8ResetMatchesReplay()
    {
        // Given: A real reset whose selected up, gate, and down matrices use blockwise q8 state.
        CompletedResetValidationScenario scenario = CompletedResetValidationTestContext.Create(useHybridQ8: true);

        // When: diagnostics independently decodes, clears, and re-encodes each touched q8 block.
        CompletedResetValidation receipt = CompletedResetValidationOperation.ValidateCompletedReset(scenario.Request);

        // Then: The same positive receipt binds the hybrid event and its single selected unit.
        Assert.Equal(scenario.Candidate.EventSha256, receipt.ResetEventSha256);
        Assert.Equal(1, receipt.ValidatedSelectionCount);
        Assert.Equal(OptimizerVariant.HybridBlockwiseAdamW8Bit, scenario.Candidate.OptimizerState.OptimizerVariant);
    }
}
