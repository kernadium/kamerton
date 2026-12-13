using System;
using System.Buffers.Binary;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.State;
using Kamerton.OptimizerSupport;
using Kamerton.TensorPack;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Optimizer.State;

/// <summary>Verifies nonzero and invalid persisted q8 optimizer-state blocks.</summary>
public sealed class OptimizerStateQ8RecordAdmissionTests
{
    /// <summary>Verifies both q8 moment kinds preserve one valid nonzero block exactly.</summary>
    [Fact]
    public void ShouldRoundTripNonzeroBlocksWhenRequiredEndpointsArePresent()
    {
        // Given: Fresh hybrid records with valid signed and unsigned nonzero first blocks
        (ParameterShapePlan plan, OptimizerState state, TensorPackRecord[] records) = FreshRecords();
        SetScale(records, ".first_moment.moment_scale", 0.5F);
        SetCode(records, ".first_moment.moment_code", elementIndex: 0, code: 0);
        SetCode(records, ".first_moment.moment_code", elementIndex: 1, OptimizerQ8Codebooks.SignedZeroCode);
        SetScale(records, ".second_moment.moment_scale", 0.25F);
        SetCode(records, ".second_moment.moment_code", elementIndex: 0, OptimizerQ8Codebooks.UnitEndpointCode);
        byte[] expectedWire = TensorPackCodec.WriteTensorPack(records);

        // When: Complete record admission reconstructs and re-encodes the private state
        OptimizerState reconstructed = OptimizerStateRecords.CreateCandidateFromRecords(
            plan,
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            state.ParameterGenerationId,
            records
        );
        byte[] observedWire = OptimizerStateRecordTestFixture.Encode(plan, reconstructed);

        // Then: Endpoints, nonzero scales, and the signed-zero code survive byte-for-byte
        Assert.Equal(expectedWire, observedWire);
    }

    /// <summary>Verifies a positive-scale one-element tail block is sliced and retained exactly.</summary>
    [Fact]
    public void ShouldRoundTripPartialFinalBlockWhenLaterQ8BlockIsNonzero()
    {
        // Given: A 4,097-element q8 tensor whose seventeenth scale owns one endpoint code
        ModelConfiguration model = OptimizerStateRecordTestFixture.Model(
            inputWidth: 241,
            modelWidth: 17,
            intermediateWidth: 241,
            blockCount: 1,
            outputWidth: 241,
            outputBias: true
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerState state = OptimizerStateRecordTestFixture.State(model, OptimizerVariant.HybridBlockwiseAdamW8Bit);
        TensorPackRecord[] records = OptimizerStateRecordTestFixture.Decode(
            plan,
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            OptimizerStateRecordTestFixture.Encode(plan, state)
        );
        const string CodeName = "blocks.00000000.down_projection.weight.second_moment.moment_code";
        const string ScaleName = "blocks.00000000.down_projection.weight.second_moment.moment_scale";
        SetScale(records, ScaleName, 0.75F, blockIndex: 16);
        SetCode(records, CodeName, elementIndex: 4096, OptimizerQ8Codebooks.UnitEndpointCode);
        byte[] expectedWire = TensorPackCodec.WriteTensorPack(records);

        // When: Complete admission validates the partial final slice and re-encodes the state
        OptimizerState reconstructed = OptimizerStateRecords.CreateCandidateFromRecords(
            plan,
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            state.ParameterGenerationId,
            records
        );
        byte[] observedWire = OptimizerStateRecordTestFixture.Encode(plan, reconstructed);

        // Then: The later scale, its one-element tail, and the complete pack remain byte-exact
        Assert.Equal(4097, records[FindRecord(records, CodeName)].Payload.Length);
        Assert.Equal(17 * sizeof(float), records[FindRecord(records, ScaleName)].Payload.Length);
        Assert.Equal(expectedWire, observedWire);
    }

    /// <summary>Verifies every forbidden q8 scale class refuses complete state admission.</summary>
    /// <param name="recordSuffix">The moment-scale record kind under test.</param>
    /// <param name="scaleBits">The exact invalid binary32 scale word.</param>
    [Theory]
    [InlineData(".first_moment.moment_scale", unchecked((int)0xBF80_0000U), Label = "negative-scale")]
    [InlineData(".first_moment.moment_scale", int.MinValue, Label = "negative-zero-scale")]
    public void ShouldRefuseCompleteStateWhenQ8ScaleIsInvalid(string recordSuffix, int scaleBits)
    {
        // Given: Complete hybrid records with one negative, negative-zero, or nonfinite scale
        (ParameterShapePlan plan, OptimizerState state, TensorPackRecord[] records) = FreshRecords();
        SetScaleBits(records, recordSuffix, scaleBits);

        // When: Strict q8 block admission authenticates the scale domain
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateRecords.CreateCandidateFromRecords(
                plan,
                OptimizerVariant.HybridBlockwiseAdamW8Bit,
                state.ParameterGenerationId,
                records
            )
        );

        // Then: The entire state refuses with the exact scale-domain diagnostic
        Assert.Equal("Q8 moment scales must be finite, nonnegative, and positive zero.", error.Message);
    }

    /// <summary>Verifies nonfinite q8 scales retain strict classification.</summary>
    /// <param name="recordSuffix">The moment-scale record kind under test.</param>
    /// <param name="scaleBits">The exact nonfinite binary32 scale word.</param>
    [Theory]
    [InlineData(".first_moment.moment_scale", 0x7FC0_0000, Label = "nan-scale")]
    [InlineData(".second_moment.moment_scale", 0x7F80_0000, Label = "infinite-scale")]
    public void ShouldPreserveStrictFailureClassWhenQ8ScaleIsNonfinite(string recordSuffix, int scaleBits)
    {
        // Given: Complete hybrid records with one nonfinite q8 scale
        (ParameterShapePlan plan, OptimizerState state, TensorPackRecord[] records) = FreshRecords();
        SetScaleBits(records, recordSuffix, scaleBits);

        // When: Strict q8 block admission authenticates the scale
        NonFiniteException error = Assert.Throws<NonFiniteException>(() =>
            OptimizerStateRecords.CreateCandidateFromRecords(
                plan,
                OptimizerVariant.HybridBlockwiseAdamW8Bit,
                state.ParameterGenerationId,
                records
            )
        );

        // Then: The runner can retain the nonfinite exit classification
        Assert.Contains("Q8 moment scale", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies zero-scale blocks accept only each moment kind's canonical zero code.</summary>
    /// <param name="recordSuffix">The moment-code record kind under test.</param>
    /// <param name="invalidCode">The noncanonical code placed in its zero-scale block.</param>
    [Theory]
    [InlineData(".first_moment.moment_code", 128, Label = "signed-noncanonical-zero-code")]
    [InlineData(".second_moment.moment_code", OptimizerQ8Codebooks.UnitEndpointCode, Label = "unsigned-nonzero-code")]
    public void ShouldRefuseCompleteStateWhenZeroScaleCodeIsNoncanonical(string recordSuffix, byte invalidCode)
    {
        // Given: A fresh zero-scale block containing one noncanonical zero representation
        (ParameterShapePlan plan, OptimizerState state, TensorPackRecord[] records) = FreshRecords();
        SetCode(records, recordSuffix, elementIndex: 0, invalidCode);

        // When: Strict q8 block admission checks zero-scale canonicality
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateRecords.CreateCandidateFromRecords(
                plan,
                OptimizerVariant.HybridBlockwiseAdamW8Bit,
                state.ParameterGenerationId,
                records
            )
        );

        // Then: The entire state refuses instead of normalizing the persisted code
        Assert.Equal("A zero-scale q8 block must use its canonical zero code.", error.Message);
    }

    /// <summary>Verifies an unsigned nonzero block requires its unit endpoint code.</summary>
    [Fact]
    public void ShouldRefuseCompleteStateWhenUnsignedNonzeroBlockHasNoEndpoint()
    {
        // Given: A second-moment block with positive scale but only unsigned zero codes
        (ParameterShapePlan plan, OptimizerState state, TensorPackRecord[] records) = FreshRecords();
        SetScale(records, ".second_moment.moment_scale", 1.0F);

        // When: Strict q8 block admission checks the unsigned endpoint invariant
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateRecords.CreateCandidateFromRecords(
                plan,
                OptimizerVariant.HybridBlockwiseAdamW8Bit,
                state.ParameterGenerationId,
                records
            )
        );

        // Then: The entire state refuses the unrepresentable nonzero block
        Assert.Equal("A nonzero q8 block must contain its required endpoint code.", error.Message);
    }

    private static (ParameterShapePlan Plan, OptimizerState State, TensorPackRecord[] Records) FreshRecords()
    {
        ModelConfiguration model = OptimizerStateRecordTestFixture.HybridModel();
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        OptimizerState state = OptimizerStateRecordTestFixture.State(model, OptimizerVariant.HybridBlockwiseAdamW8Bit);
        byte[] wire = OptimizerStateRecordTestFixture.Encode(plan, state);
        TensorPackRecord[] records = OptimizerStateRecordTestFixture.Decode(
            plan,
            OptimizerVariant.HybridBlockwiseAdamW8Bit,
            wire
        );
        return (plan, state, records);
    }

    private static void SetCode(TensorPackRecord[] records, string recordSuffix, int elementIndex, byte code)
    {
        int recordIndex = FindRecord(records, recordSuffix);
        TensorPackRecord record = records[recordIndex];
        byte[] payload = record.Payload.ToArray();
        payload[elementIndex] = code;
        records[recordIndex] = Replace(record, payload);
    }

    private static void SetScale(TensorPackRecord[] records, string recordSuffix, float scale, int blockIndex = 0)
    {
        SetScaleBits(records, recordSuffix, BitConverter.SingleToInt32Bits(scale), blockIndex);
    }

    private static void SetScaleBits(TensorPackRecord[] records, string recordSuffix, int scaleBits, int blockIndex = 0)
    {
        int recordIndex = FindRecord(records, recordSuffix);
        TensorPackRecord record = records[recordIndex];
        byte[] payload = record.Payload.ToArray();
        BinaryPrimitives.WriteInt32LittleEndian(payload.AsSpan(blockIndex * sizeof(float), sizeof(float)), scaleBits);
        records[recordIndex] = Replace(record, payload);
    }

    private static int FindRecord(TensorPackRecord[] records, string suffix)
    {
        int recordIndex = Array.FindIndex(records, record => record.Name.EndsWith(suffix, StringComparison.Ordinal));
        return recordIndex >= 0 ? recordIndex : throw new InvalidOperationException("The q8 test record is absent.");
    }

    private static TensorPackRecord Replace(TensorPackRecord record, byte[] payload)
    {
        return new TensorPackRecord(record.Name, record.DType, record.Dimensions, payload);
    }
}
