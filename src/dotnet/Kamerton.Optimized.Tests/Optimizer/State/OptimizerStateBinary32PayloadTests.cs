using System;
using System.Collections.Generic;
using System.IO;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.OptimizerSupport;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Optimized.Tests.Optimizer.State;

/// <summary>Verifies chunk-exact little-endian optimizer-state binary32 emission.</summary>
public sealed class WhenOptimizerStateBinary32PayloadIsEncoded
{
    private const byte GuardByte = 0xA5;
    private const int MiddleByteCount = 13;

    /// <summary>Verifies all four stream alignments match canonical bytes and decoding.</summary>
    /// <param name="byteOffset">The source offset selecting one binary32 byte alignment.</param>
    [Theory]
    [InlineData(0, Label = "aligned")]
    [InlineData(1, Label = "one-byte-offset")]
    [InlineData(2, Label = "two-byte-offset")]
    [InlineData(3, Label = "three-byte-offset")]
    public void ShouldRoundTripCanonicalBytesWhenReadStartsAtAlignment(int byteOffset)
    {
        // Given: Valid cohort products containing exact minimum and maximum subnormal words.
        ParameterShapePlan plan = ParameterShapePlan.Create(OptimizerFacadeTestContext.Model());
        OptimizerState state = CreateStateWithSubnormalCohortProducts(plan);
        IReadOnlyList<ITensorPackRecordSource> records = OptimizerStateRecordSources.Create(plan, state);
        ITensorPackRecordSource record = records[records.Count - 3];
        float[] values = state.CohortAges.FirstBetaProduct.ToArray();
        byte[] canonicalPayload = OptimizerStateRecordPayload.EncodeBinary32(values);
        byte[] observedPayload = new byte[canonicalPayload.Length];
        byte[] guardedDestination = new byte[MiddleByteCount + 2];
        byte[] endOfStreamGuardedDestination = new byte[3];
        Array.Fill(guardedDestination, GuardByte);
        Array.Fill(endOfStreamGuardedDestination, GuardByte);

        // When: Three reads force a tail, the selected head/bulk/tail alignment, and completion.
        int prefixByteCount;
        int middleByteCount;
        int tailByteCount;
        int endOfStreamByteCount;
        using (Stream source = record.OpenPayloadSource())
        {
            prefixByteCount = source.Read(observedPayload.AsSpan(0, byteOffset));
            middleByteCount = source.Read(guardedDestination, 1, MiddleByteCount);
            guardedDestination.AsSpan(1, MiddleByteCount).CopyTo(observedPayload.AsSpan(byteOffset));
            int tailOffset = checked(byteOffset + MiddleByteCount);
            tailByteCount = source.Read(observedPayload.AsSpan(tailOffset));
            endOfStreamByteCount = source.Read(endOfStreamGuardedDestination, 1, 1);
        }
        TensorPackRecord roundTripRecord = new(record.Name, record.DType, record.Dimensions.Span, observedPayload);
        float[] roundTripped = OptimizerStateRecordPayload.DecodeBinary32(roundTripRecord);

        // Then: The real stream writes exact bytes, guards, extent, and subnormal lane words.
        Assert.Equal(byteOffset, prefixByteCount);
        Assert.Equal(MiddleByteCount, middleByteCount);
        Assert.Equal(canonicalPayload.Length - byteOffset - MiddleByteCount, tailByteCount);
        Assert.Equal(0, endOfStreamByteCount);
        Assert.Equal(GuardByte, guardedDestination[0]);
        Assert.Equal(GuardByte, guardedDestination[^1]);
        Assert.Equal([GuardByte, GuardByte, GuardByte], endOfStreamGuardedDestination);
        Assert.Equal(canonicalPayload, observedPayload);
        Assert.Equal(0x0000_0001U, BitConverter.SingleToUInt32Bits(roundTripped[0]));
        Assert.Equal(0x007F_FFFFU, BitConverter.SingleToUInt32Bits(roundTripped[1]));
        for (int valueIndex = 0; valueIndex < values.Length; valueIndex++)
        {
            Assert.Equal(
                BitConverter.SingleToUInt32Bits(values[valueIndex]),
                BitConverter.SingleToUInt32Bits(roundTripped[valueIndex])
            );
        }
    }

    private static OptimizerState CreateStateWithSubnormalCohortProducts(ParameterShapePlan plan)
    {
        OptimizerTestParameterSource parameters = new(
            plan,
            OptimizerFacadeTestContext.InitialGeneration,
            initialValue: 1.0F
        );
        OptimizerState fresh = OptimizerStateFactory.Create(OptimizerFacadeTestContext.Optimizer(), plan, parameters);
        float[] firstBetaProduct = fresh.CohortAges.FirstBetaProduct.ToArray();
        firstBetaProduct[0] = BitConverter.UInt32BitsToSingle(0x0000_0001U);
        firstBetaProduct[1] = BitConverter.UInt32BitsToSingle(0x007F_FFFFU);
        UpdateCohortAgeState ages = UpdateCohortAgeState.CreateAuthenticated(
            checked((ulong)firstBetaProduct.Length),
            firstBetaProduct,
            fresh.CohortAges.SecondBetaProduct,
            fresh.CohortAges.UpdateCount
        );
        return OptimizerState.CreateAuthenticated(fresh.Payload, ages, fresh.ParameterGenerationId);
    }
}
