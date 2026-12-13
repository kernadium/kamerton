using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Tests.Parameter.Registry;
using Kamerton.TensorPack;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Optimizer.State;

/// <summary>Verifies exact optimizer-state record inventories and wire known answers.</summary>
public sealed class OptimizerStateRecordKnownAnswerTests
{
    /// <summary>Verifies fresh state matches canonical record and TensorPack identities.</summary>
    /// <param name="optimizerVariantValue">The closed optimizer variant value.</param>
    /// <param name="inputWidth">The input feature count.</param>
    /// <param name="modelWidth">The residual-stream width.</param>
    /// <param name="intermediateWidth">The gated-MLP expansion width.</param>
    /// <param name="outputWidth">The prediction width.</param>
    /// <param name="expectedRecordCount">The exact physical record count.</param>
    /// <param name="expectedPayloadByteCount">The exact summed payload size.</param>
    /// <param name="expectedFileByteCount">The exact TensorPack size.</param>
    /// <param name="expectedSha256">The independent canonical TensorPack identity.</param>
    [Theory]
    [InlineData(
        (int)OptimizerVariant.AdamW32,
        2,
        2,
        3,
        2,
        19,
        352,
        2512,
        "c12ca3f0177feb4c22f9a033167112f2e3d94407faa8f649a7deceead39c3f5c",
        Label = "adamw32-small-biased"
    )]
    [InlineData(
        (int)OptimizerVariant.HybridBlockwiseAdamW8Bit,
        64,
        64,
        64,
        64,
        29,
        45704,
        49408,
        "c0b2099b004d55cc87aca5bc2f0d6c12391a769ea2a759d26c382674357114da",
        Label = "hybrid-five-full-q8-blocks"
    )]
    [InlineData(
        (int)OptimizerVariant.HybridBlockwiseAdamW8Bit,
        241,
        17,
        241,
        241,
        29,
        48122,
        51780,
        "bfce2ff0db8b10c56a3adfd978d595f98fd3809001347e94836e8e958230e2bd",
        Label = "hybrid-five-partial-q8-blocks"
    )]
    public void ShouldMatchCanonicalKnownAnswerWhenFreshStateIsEncoded(
        int optimizerVariantValue,
        int inputWidth,
        int modelWidth,
        int intermediateWidth,
        int outputWidth,
        int expectedRecordCount,
        int expectedPayloadByteCount,
        int expectedFileByteCount,
        string expectedSha256
    )
    {
        // Given: A fresh complete state at one independently derived canonical KAT shape
        OptimizerVariant variant = (OptimizerVariant)optimizerVariantValue;
        ModelConfiguration model = OptimizerStateRecordTestFixture.Model(
            inputWidth,
            modelWidth,
            intermediateWidth,
            blockCount: 1,
            outputWidth,
            outputBias: true
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerState state = OptimizerStateRecordTestFixture.State(model, variant);

        // When: Semantic records are encoded and admitted in physical TensorPack order
        TensorPackRecord[] semanticRecords = OptimizerStateRecords.CreateRecords(plan, state);
        byte[] encoded = TensorPackCodec.WriteTensorPack(semanticRecords);
        TensorPackResourceBudget budget = OptimizerStateResourceBudget.Derive(plan, variant);
        TensorPackRecord[] physicalRecords = TensorPackCodec.ReadTensorPack(encoded, expectedSha256, budget);

        // Then: Inventory, payload, file bytes, lexical order, and complete identity are exact
        Assert.Equal(expectedRecordCount, semanticRecords.Length);
        Assert.Equal(expectedRecordCount, physicalRecords.Length);
        Assert.Equal(expectedPayloadByteCount, physicalRecords.Sum(RecordPayloadLength));
        Assert.Equal(expectedFileByteCount, encoded.Length);
        Assert.Equal(expectedSha256, TensorPackCodec.HashTensorPack(encoded));
        Assert.Equal((uint)expectedRecordCount, budget.MaximumTensorCount);
        Assert.Equal((ulong)expectedPayloadByteCount, budget.MaximumTotalPayloadByteCount);
        Assert.Equal((ulong)expectedFileByteCount, budget.MaximumFileByteCount);
        AssertPhysicalOrdering(semanticRecords, physicalRecords);
    }

    /// <summary>Verifies the constant-space repeated-block budget remains exact.</summary>
    /// <param name="optimizerVariantValue">The closed optimizer variant value.</param>
    /// <param name="outputBias">Whether the optional output bias is present.</param>
    [Theory]
    [InlineData((int)OptimizerVariant.AdamW32, false, Label = "adamw32-without-bias")]
    [InlineData((int)OptimizerVariant.AdamW32, true, Label = "adamw32-with-bias")]
    [InlineData((int)OptimizerVariant.HybridBlockwiseAdamW8Bit, false, Label = "hybrid-without-bias")]
    [InlineData((int)OptimizerVariant.HybridBlockwiseAdamW8Bit, true, Label = "hybrid-with-bias")]
    public void ShouldEqualEncodedBoundsWhenRepeatedBlockCycleIsExercised(int optimizerVariantValue, bool outputBias)
    {
        // Given: A 65-block graph crossing the resource-budget remainder cycle
        OptimizerVariant variant = (OptimizerVariant)optimizerVariantValue;
        ModelConfiguration model = OptimizerStateRecordTestFixture.Model(
            inputWidth: 2,
            modelWidth: 2,
            intermediateWidth: 3,
            blockCount: 65,
            outputWidth: 2,
            outputBias
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerState state = OptimizerStateRecordTestFixture.State(model, variant);

        // When: The closed-form bounds and complete materialized pack are produced independently
        TensorPackRecord[] records = OptimizerStateRecords.CreateRecords(plan, state);
        byte[] encoded = TensorPackCodec.WriteTensorPack(records);
        TensorPackResourceBudget budget = OptimizerStateResourceBudget.Derive(plan, variant);

        // Then: Every derived limit equals the actual canonical wire representation
        Assert.Equal((uint)records.Length, budget.MaximumTensorCount);
        Assert.Equal((ulong)records.Sum(RecordPayloadLength), budget.MaximumTotalPayloadByteCount);
        Assert.Equal((ulong)encoded.Length, budget.MaximumFileByteCount);
    }

    private static void AssertPhysicalOrdering(
        IReadOnlyList<TensorPackRecord> semanticRecords,
        IReadOnlyList<TensorPackRecord> physicalRecords
    )
    {
        string[] semanticNames = [.. semanticRecords.Select(record => record.Name)];
        string[] expectedPhysicalNames = [.. semanticNames.OrderBy(name => name, StringComparer.Ordinal)];
        Assert.False(semanticNames.SequenceEqual(expectedPhysicalNames));
        Assert.Equal(expectedPhysicalNames, physicalRecords.Select(record => record.Name));
    }

    private static int RecordPayloadLength(TensorPackRecord record)
    {
        return record.Payload.Length;
    }
}

/// <summary>Verifies private state reconstruction and complete refusal behavior.</summary>
public sealed class OptimizerStateRecordAdmissionTests
{
    /// <summary>Verifies decoded state owns its records and preserves exact wire bytes.</summary>
    /// <param name="optimizerVariantValue">The closed optimizer variant value.</param>
    /// <param name="width">A width that selects the intended storage representations.</param>
    [Theory]
    [InlineData((int)OptimizerVariant.AdamW32, 2, Label = "adamw32")]
    [InlineData((int)OptimizerVariant.HybridBlockwiseAdamW8Bit, 64, Label = "hybrid-q8")]
    public void ShouldRoundTripWithoutAliasingWhenPhysicalRecordsAreAuthenticated(int optimizerVariantValue, int width)
    {
        // Given: One exact physical record inventory for a complete fresh optimizer state
        OptimizerVariant variant = (OptimizerVariant)optimizerVariantValue;
        ModelConfiguration model = OptimizerStateRecordTestFixture.Model(
            width,
            width,
            width,
            blockCount: 1,
            width,
            outputBias: true
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerState sourceState = OptimizerStateRecordTestFixture.State(model, variant);
        byte[] sourceWire = OptimizerStateRecordTestFixture.Encode(plan, sourceState);
        TensorPackRecord[] callerRecords = OptimizerStateRecordTestFixture.Decode(plan, variant, sourceWire);

        // When: State is reconstructed before the caller replaces its record-array member
        OptimizerState reconstructed = OptimizerStateRecords.CreateCandidateFromRecords(
            plan,
            variant,
            sourceState.ParameterGenerationId,
            callerRecords
        );
        callerRecords[0] = new TensorPackRecord("caller.replacement", ElementDType.Unsigned8, [1], [0]);
        sourceWire[0] ^= byte.MaxValue;
        byte[] reconstructedWire = OptimizerStateRecordTestFixture.Encode(plan, reconstructed);

        // Then: The private complete candidate remains byte-exact and generation-bound
        Assert.Equal(OptimizerStateRecordTestFixture.Encode(plan, sourceState), reconstructedWire);
        Assert.Equal(sourceState.ParameterGenerationId.Value, reconstructed.ParameterGenerationId.Value);
    }

    /// <summary>Verifies exact physical inventory authentication rejects every adjacent mutation.</summary>
    /// <param name="mutation">The one inventory mutation to apply.</param>
    [Theory]
    [InlineData("missing", Label = "missing-record")]
    [InlineData("extra", Label = "extra-record")]
    [InlineData("wrong-order", Label = "wrong-physical-order")]
    [InlineData("wrong-name", Label = "wrong-name")]
    [InlineData("wrong-dtype", Label = "wrong-dtype")]
    [InlineData("wrong-shape", Label = "wrong-shape")]
    public void ShouldRefuseCompleteCandidateWhenRecordInventoryIsInvalid(string mutation)
    {
        // Given: Authenticated AdamW32 records with one exact inventory-level mutation
        ModelConfiguration model = OptimizerStateRecordTestFixture.SmallModel();
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerState state = OptimizerStateRecordTestFixture.State(model, OptimizerVariant.AdamW32);
        TensorPackRecord[] records = OptimizerStateRecordTestFixture.Decode(
            plan,
            OptimizerVariant.AdamW32,
            OptimizerStateRecordTestFixture.Encode(plan, state)
        );
        TensorPackRecord[] malformed = MutateInventory(records, mutation);

        // When: Strict optimizer-state admission validates the complete physical inventory
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateRecords.CreateCandidateFromRecords(
                plan,
                OptimizerVariant.AdamW32,
                state.ParameterGenerationId,
                malformed
            )
        );

        // Then: No partial state escapes and the exact mutation has a diagnostic refusal
        Assert.False(string.IsNullOrWhiteSpace(error.Message));
    }

    /// <summary>Verifies authenticated bytes cannot violate logical optimizer-state domains.</summary>
    /// <param name="mutation">The one semantic payload mutation to apply.</param>
    /// <param name="optimizerVariantValue">The variant whose semantic rule is exercised.</param>
    [Theory]
    [InlineData("negative-second", (int)OptimizerVariant.AdamW32, Label = "negative-second")]
    [InlineData("nonfinite-first", (int)OptimizerVariant.AdamW32, Label = "nonfinite-first")]
    [InlineData("beta-above-one", (int)OptimizerVariant.AdamW32, Label = "beta-above-one")]
    [InlineData("beta-negative-zero", (int)OptimizerVariant.AdamW32, Label = "beta-negative-zero")]
    [InlineData("noncanonical-zero-code", (int)OptimizerVariant.HybridBlockwiseAdamW8Bit, Label = "hybrid-zero-code")]
    [InlineData(
        "nonzero-scale-without-endpoint",
        (int)OptimizerVariant.HybridBlockwiseAdamW8Bit,
        Label = "hybrid-missing-endpoint"
    )]
    public void ShouldRefuseCompleteCandidateWhenRecordPayloadIsSemanticallyInvalid(
        string mutation,
        int optimizerVariantValue
    )
    {
        // Given: A complete physical inventory with one authenticated semantic corruption
        OptimizerVariant variant = (OptimizerVariant)optimizerVariantValue;
        ModelConfiguration model =
            variant == OptimizerVariant.AdamW32
                ? OptimizerStateRecordTestFixture.SmallModel()
                : OptimizerStateRecordTestFixture.HybridModel();
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerState state = OptimizerStateRecordTestFixture.State(model, variant);
        TensorPackRecord[] records = OptimizerStateRecordTestFixture.Decode(
            plan,
            variant,
            OptimizerStateRecordTestFixture.Encode(plan, state)
        );
        TensorPackRecord[] malformed = MutatePayload(records, mutation);

        // When: Strict admission validates logical moments, q8 blocks, and cohort products
        void Admit()
        {
            _ = OptimizerStateRecords.CreateCandidateFromRecords(plan, variant, state.ParameterGenerationId, malformed);
        }

        Exception error =
            mutation == "nonfinite-first"
                ? Assert.Throws<NonFiniteException>(Admit)
                : Assert.Throws<OptimizerException>(Admit);

        // Then: The semantically impossible candidate is refused without partial publication
        Assert.False(string.IsNullOrWhiteSpace(error.Message));
    }

    private static TensorPackRecord[] MutateInventory(TensorPackRecord[] records, string mutation)
    {
        TensorPackRecord first = records[0];
        return mutation switch
        {
            "missing" => records[1..],
            "extra" => [.. records, new TensorPackRecord("zz.unexpected", ElementDType.Unsigned8, [1], [0])],
            "wrong-order" => [.. records.Reverse()],
            "wrong-name" => Replace(records, 0, "a.unexpected", first.DType, first.Dimensions),
            "wrong-dtype" => Replace(records, 0, first.Name, ElementDType.Unsigned32, first.Dimensions),
            "wrong-shape" => Replace(records, 0, first.Name, first.DType, [1, first.ElementCount]),
            _ => throw new InvalidOperationException("Unknown inventory mutation."),
        };
    }

    private static TensorPackRecord[] MutatePayload(TensorPackRecord[] records, string mutation)
    {
        string suffix = PayloadMutationSuffix(mutation);
        int recordIndex = Array.FindIndex(records, record => record.Name.EndsWith(suffix, StringComparison.Ordinal));
        TensorPackRecord record = records[recordIndex];
        byte[] payload = record.Payload.ToArray();
        if (mutation == "noncanonical-zero-code")
        {
            payload[0] = 0;
        }
        else
        {
            float value = PayloadMutationValue(mutation);
            BinaryPrimitives.WriteInt32LittleEndian(payload, BitConverter.SingleToInt32Bits(value));
        }

        return Replace(records, recordIndex, record.Name, record.DType, record.Dimensions, payload);
    }

    private static string PayloadMutationSuffix(string mutation)
    {
        return mutation switch
        {
            "negative-second" => ".second_moment",
            "nonfinite-first" => ".first_moment",
            "beta-above-one" => "optimizer_state.first_beta_product",
            "beta-negative-zero" => "optimizer_state.second_beta_product",
            "noncanonical-zero-code" => ".first_moment.moment_code",
            "nonzero-scale-without-endpoint" => ".first_moment.moment_scale",
            _ => throw new InvalidOperationException("Unknown payload mutation."),
        };
    }

    private static float PayloadMutationValue(string mutation)
    {
        return mutation switch
        {
            "negative-second" => -1.0F,
            "nonfinite-first" => float.NaN,
            "beta-above-one" => 1.25F,
            "beta-negative-zero" => -0.0F,
            _ => 1.0F,
        };
    }

    private static TensorPackRecord[] Replace(
        TensorPackRecord[] records,
        int recordIndex,
        string name,
        ElementDType dtype,
        ReadOnlySpan<ulong> dimensions,
        byte[]? payload = null
    )
    {
        TensorPackRecord[] changed = (TensorPackRecord[])records.Clone();
        changed[recordIndex] = new TensorPackRecord(name, dtype, dimensions, payload ?? records[recordIndex].Payload);
        return changed;
    }
}

internal static class OptimizerStateRecordTestFixture
{
    internal static ModelConfiguration SmallModel()
    {
        return Model(2, 2, 3, 1, 2, outputBias: true);
    }

    internal static ModelConfiguration HybridModel()
    {
        return Model(64, 64, 64, 1, 64, outputBias: true);
    }

    internal static ModelConfiguration Model(
        int inputWidth,
        int modelWidth,
        int intermediateWidth,
        int blockCount,
        int outputWidth,
        bool outputBias
    )
    {
        return new ModelConfiguration(
            inputWidth,
            modelWidth,
            intermediateWidth,
            blockCount,
            outputWidth,
            outputBias,
            rmsEpsilon: 1.0E-6
        );
    }

    internal static OptimizerState State(ModelConfiguration model, OptimizerVariant variant)
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        CandidateFixture fixture = ParameterRegistryTestData.Candidates(model);
        ParameterRegistry registry = ParameterRegistry.CreateInitial(model, fixture.Candidates);
        OptimizerConfiguration configuration = new(
            variant,
            learningRate: 0.01,
            betaOne: 0.9,
            betaTwo: 0.99,
            optimizerEpsilon: 1.0E-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );
        return OptimizerStateFactory.Create(configuration, plan, new OptimizerParameterSourceAdapter(registry));
    }

    internal static byte[] Encode(ParameterShapePlan plan, OptimizerState state)
    {
        return TensorPackCodec.WriteTensorPack(OptimizerStateRecords.CreateRecords(plan, state));
    }

    internal static TensorPackRecord[] Decode(ParameterShapePlan plan, OptimizerVariant variant, byte[] encoded)
    {
        return TensorPackCodec.ReadTensorPack(
            encoded,
            TensorPackCodec.HashTensorPack(encoded),
            OptimizerStateResourceBudget.Derive(plan, variant)
        );
    }
}
