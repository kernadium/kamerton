using System;
using System.Collections.Generic;
using System.IO;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.State;
using Kamerton.OptimizerSupport;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.State;

/// <summary>Verifies streamed optimizer records cannot escape incomplete or aborted staging.</summary>
public sealed class WhenOptimizerRecordStagingTransitions
{
    /// <summary>Verifies common capture keeps schema, decode, payload, cohort, age and state order.</summary>
    [Fact]
    public void ShouldPreserveCaptureOrderWhenRecordsBecomeACandidate()
    {
        // Given: A real ordered inventory and an observing engine-owned candidate factory.
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        ParameterShapePlan plan = context.ParameterPlan;
        OptimizerState state = context.Candidate.OptimizerState;
        byte[] before = Encode(plan, state);
        TensorPackRecord[] records = TensorPackCodec.ReadTensorPack(
            before,
            TensorPackCodec.HashTensorPack(before),
            OptimizerStateResourceBudget.Derive(plan, state.OptimizerVariant)
        );
        List<string> calls = [];
        ObservedCandidateFactory factory = new(new OptimizerStateRecordAdmission(plan, state.OptimizerVariant), calls);

        // When: The shared coordinator consumes the actual engine factory and physical records.
        OptimizerState captured = OptimizerRecordCandidateAdmission.FromRecords<
            ParameterShapeDescriptor,
            OptimizerParameterSemantics,
            OptimizerStatePayload,
            OptimizerState,
            ObservedCandidateFactory
        >(factory, state.ParameterGenerationId, records);

        // Then: Engine construction follows authentication and decoding, retaining every state byte.
        Assert.Equal(
            ["inventory-count", "physical-schema", "parameter-plan", "storage-policy", "payload", "cohorts", "state"],
            calls
        );
        Assert.Equal(before, Encode(plan, captured));
    }

    /// <summary>Verifies a sink refuses an absent physical inventory before allocation.</summary>
    [Fact]
    public void ShouldRejectConstructionWhenPhysicalInventoryIsMissing()
    {
        // Given: No authenticated physical record inventory is supplied.
        OptimizerStateRecordDescriptor[] missing = null!;

        // When: The sink attempts to establish its expected record inventory.
        ArgumentNullException error = Assert.Throws<ArgumentNullException>(() =>
            new OptimizerStateStagedRecordSink(missing)
        );

        // Then: The refusal identifies the missing constructor authority.
        Assert.Equal("expectedRecords", error.ParamName);
    }

    /// <summary>Verifies complete bytes require closed writers and abort cannot mutate a captured state.</summary>
    /// <param name="hybrid">Whether the records include q8 codes and scales.</param>
    [Theory]
    [InlineData(false, Label = "binary32-records")]
    [InlineData(true, Label = "q8-records")]
    public void ShouldAdmitOnlyClosedRecordsWhenStagingCompletesThenAborts(bool hybrid)
    {
        // Given: A real physical optimizer inventory and an uncommitted private sink.
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(
            hybrid ? OptimizerVariant.HybridBlockwiseAdamW8Bit : OptimizerVariant.AdamW32
        );
        ParameterShapePlan plan = context.ParameterPlan;
        OptimizerState state = context.Candidate.OptimizerState;
        byte[] before = Encode(plan, state);
        TensorPackRecord[] records = TensorPackCodec.ReadTensorPack(
            before,
            TensorPackCodec.HashTensorPack(before),
            OptimizerStateResourceBudget.Derive(plan, state.OptimizerVariant)
        );
        OptimizerStateStagedRecordSink sink = new(
            OptimizerStateRecordLayout.CreatePhysical(plan, state.OptimizerVariant)
        );
        Stream? finalWriter = null;
        Assert.Throws<InvalidOperationException>(sink.GetAuthenticatedRecords);

        // When: Every record is written in unaligned chunks but the final writer remains open.
        for (int index = 0; index < records.Length; index++)
        {
            TensorPackRecord record = records[index];
            Stream writer = sink.OpenRecord(Descriptor(record));
            byte[] payload = record.Payload.ToArray();
            writer.Write(payload, 0, 1);
            writer.Write(payload.AsSpan(1));
            if (index == records.Length - 1)
            {
                finalWriter = writer;
            }
            else
            {
                writer.Dispose();
            }
        }
        Assert.Throws<OptimizerException>(() => sink.OpenRecord(Descriptor(records[0])));
        Assert.Throws<OptimizerException>(sink.Commit);
        Assert.NotNull(finalWriter);
        finalWriter.Dispose();
        sink.Commit();
        OptimizerState captured = OptimizerRecordCandidateAdmission.FromDecodedRecords<
            ParameterShapeDescriptor,
            OptimizerParameterSemantics,
            OptimizerStatePayload,
            OptimizerState,
            OptimizerStateRecordAdmission
        >(
            new OptimizerStateRecordAdmission(plan, state.OptimizerVariant),
            state.ParameterGenerationId,
            sink.GetAuthenticatedRecords()
        );
        Assert.Throws<InvalidOperationException>(sink.Commit);
        sink.Abort();
        sink.Abort();

        // Then: The admitted state owns exact bytes while the aborted sink permanently refuses reuse.
        Assert.Equal(before, Encode(plan, captured));
        Assert.Equal(state.ParameterGenerationId, captured.ParameterGenerationId);
        Assert.Throws<InvalidOperationException>(() => sink.OpenRecord(Descriptor(records[0])));
        Assert.Throws<InvalidOperationException>(sink.GetAuthenticatedRecords);
        Assert.Equal(before, Encode(plan, state));
    }

    /// <summary>Verifies premature EOF and writes beyond the declared record extent refuse adoption.</summary>
    /// <param name="overrun">Whether the writer exceeds rather than falls short of its extent.</param>
    [Theory]
    [InlineData(false, Label = "underwritten-record")]
    [InlineData(true, Label = "overwritten-record")]
    public void ShouldExposeNoStateWhenRecordExtentIsViolated(bool overrun)
    {
        // Given: One expected record and a private sink with the rest of its inventory absent.
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        ParameterShapePlan plan = context.ParameterPlan;
        OptimizerState state = context.Candidate.OptimizerState;
        TensorPackRecord[] records = OptimizerStateRecords.CreateRecords(plan, state);
        Array.Sort(records, (left, right) => StringComparer.Ordinal.Compare(left.Name, right.Name));
        TensorPackRecord record = records[0];
        OptimizerStateStagedRecordSink sink = new(
            OptimizerStateRecordLayout.CreatePhysical(plan, state.OptimizerVariant)
        );
        Stream writer = sink.OpenRecord(Descriptor(record));

        // When: The transfer violates its exact physical extent and the private sink aborts.
        if (overrun)
        {
            Assert.Throws<IOException>(() => writer.Write(new byte[record.Payload.Length + 1]));
        }
        else
        {
            writer.Write(record.Payload[..^1]);
        }
        Assert.Throws<IOException>(writer.Dispose);
        Assert.Throws<OptimizerException>(sink.Commit);
        sink.Abort();

        // Then: No partial semantic state is returned and the original remains fresh.
        Assert.Throws<InvalidOperationException>(sink.GetAuthenticatedRecords);
        Assert.Equal(0UL, state.CohortAges.UpdateCount);
        Assert.Throws<ObjectDisposedException>(() => writer.Write([1]));
    }

    /// <summary>Verifies a streamed descriptor must match every configuration-owned physical field.</summary>
    /// <param name="field">The descriptor field replaced without changing other members.</param>
    [Theory]
    [InlineData("name", Label = "foreign-name")]
    [InlineData("dtype", Label = "foreign-dtype")]
    [InlineData("shape", Label = "foreign-shape")]
    [InlineData("elements", Label = "foreign-element-count")]
    [InlineData("bytes", Label = "foreign-payload-extent")]
    public void ShouldRefuseBeforeStagingWhenDescriptorDisagreesWithPlan(string field)
    {
        // Given: One otherwise exact descriptor with an independent field substitution.
        OptimizerStateCodecTestContext context = OptimizerStateCodecTestContext.Create(OptimizerVariant.AdamW32);
        ParameterShapePlan plan = context.ParameterPlan;
        OptimizerState state = context.Candidate.OptimizerState;
        TensorPackRecord[] records = OptimizerStateRecords.CreateRecords(plan, state);
        Array.Sort(records, (left, right) => StringComparer.Ordinal.Compare(left.Name, right.Name));
        TensorPackRecordDescriptor expected = Descriptor(records[0]);
        TensorPackRecordDescriptor changed = new(
            field == "name" ? "foreign.record" : expected.Name,
            field == "dtype" ? ElementDType.Unsigned8 : expected.DType,
            field == "shape" ? [expected.ElementCount] : expected.Dimensions,
            field == "elements" ? expected.ElementCount + 1 : expected.ElementCount,
            field == "bytes" ? expected.PayloadByteCount + 1 : expected.PayloadByteCount
        );
        OptimizerStateStagedRecordSink sink = new(
            OptimizerStateRecordLayout.CreatePhysical(plan, state.OptimizerVariant)
        );

        // When: The sink authenticates the next physical descriptor before opening a writer.
        Assert.Throws<OptimizerException>(() => sink.OpenRecord(changed));

        // Then: The inventory remains incomplete and no adoption candidate exists.
        Assert.Throws<OptimizerException>(sink.Commit);
        Assert.Throws<InvalidOperationException>(sink.GetAuthenticatedRecords);
        sink.Abort();
    }

    private static byte[] Encode(ParameterShapePlan plan, OptimizerState state)
    {
        return TensorPackCodec.WriteTensorPack(OptimizerStateRecords.CreateRecords(plan, state));
    }

    private static TensorPackRecordDescriptor Descriptor(TensorPackRecord record)
    {
        return new TensorPackRecordDescriptor(
            record.Name,
            record.DType,
            record.Dimensions,
            checked((ulong)record.Payload.Length / (ulong)ElementDTypeContract.GetByteCount(record.DType)),
            (ulong)record.Payload.Length
        );
    }

    private readonly struct ObservedCandidateFactory(OptimizerStateRecordAdmission owner, List<string> calls)
        : IOptimizerRecordCandidateFactory<ParameterShapeDescriptor, OptimizerStatePayload, OptimizerState>
    {
        public IReadOnlyList<ParameterShapeDescriptor> ParameterPlan
        {
            get
            {
                calls.Add("parameter-plan");
                return owner.ParameterPlan;
            }
        }

        public OptimizerVariant Variant
        {
            get
            {
                calls.Add("storage-policy");
                return owner.Variant;
            }
        }

        public uint MaximumTensorCount
        {
            get
            {
                calls.Add("inventory-count");
                return owner.MaximumTensorCount;
            }
        }

        public OptimizerStateRecordDescriptor[] CreatePhysical()
        {
            calls.Add("physical-schema");
            return owner.CreatePhysical();
        }

        public OptimizerStatePayload CreatePayload(OptimizerParameterMomentState[] entries)
        {
            calls.Add("payload");
            return owner.CreatePayload(entries);
        }

        public ulong CreateCohortCount()
        {
            calls.Add("cohorts");
            return owner.CreateCohortCount();
        }

        public OptimizerState CreateState(
            OptimizerStatePayload payload,
            UpdateCohortAgeState ages,
            OptimizerParameterGenerationId parameterGenerationId
        )
        {
            calls.Add("state");
            return owner.CreateState(payload, ages, parameterGenerationId);
        }
    }
}
