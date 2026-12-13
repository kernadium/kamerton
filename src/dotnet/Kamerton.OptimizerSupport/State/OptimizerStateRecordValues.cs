using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.OptimizerSupport.State;

/// <summary>
/// The state values one optimizer-state record serializes: binary32 values, q8 codes or the update
/// count. Whole-record encoding and the streamed record source share this one role mapping.
/// </summary>
internal readonly ref struct OptimizerStateRecordValues
{
    private readonly ReadOnlySpan<float> binary32Values;
    private readonly ReadOnlySpan<byte> unsigned8Values;
    private readonly ulong unsigned64Value;
    private readonly OptimizerStateRecordValueKind kind;

    private OptimizerStateRecordValues(
        ReadOnlySpan<float> binary32Values,
        ReadOnlySpan<byte> unsigned8Values,
        ulong unsigned64Value,
        OptimizerStateRecordValueKind kind
    )
    {
        this.binary32Values = binary32Values;
        this.unsigned8Values = unsigned8Values;
        this.unsigned64Value = unsigned64Value;
        this.kind = kind;
    }

    private enum OptimizerStateRecordValueKind
    {
        Binary32,
        Unsigned8,
        Unsigned64,
    }

    /// <summary>Selects the values of one closed record role from one authenticated state.</summary>
    internal static OptimizerStateRecordValues Select<TDescriptor, TPolicy>(
        OptimizerStateRecordDescriptor record,
        IReadOnlyList<OptimizerParameterMomentState> payload,
        UpdateCohortAgeState cohortAges
    )
        where TDescriptor : IParameterShape
        where TPolicy : struct, IOptimizerMomentStoragePolicy<TDescriptor>
    {
        OptimizerStateRecordValues values = record.Role switch
        {
            OptimizerStateRecordRole.Binary32FirstMoment => Binary32(
                ((Binary32MomentStorage)payload[record.ParameterIndex].FirstMoment).Values
            ),
            OptimizerStateRecordRole.Binary32SecondMoment => Binary32(
                ((Binary32MomentStorage)payload[record.ParameterIndex].SecondMoment).Values
            ),
            OptimizerStateRecordRole.Q8FirstMomentCode => Unsigned8(
                ((BlockwiseQ8MomentStorage)payload[record.ParameterIndex].FirstMoment).Codes
            ),
            OptimizerStateRecordRole.Q8FirstMomentScale => Binary32(
                ((BlockwiseQ8MomentStorage)payload[record.ParameterIndex].FirstMoment).Scales
            ),
            OptimizerStateRecordRole.Q8SecondMomentCode => Unsigned8(
                ((BlockwiseQ8MomentStorage)payload[record.ParameterIndex].SecondMoment).Codes
            ),
            OptimizerStateRecordRole.Q8SecondMomentScale => Binary32(
                ((BlockwiseQ8MomentStorage)payload[record.ParameterIndex].SecondMoment).Scales
            ),
            OptimizerStateRecordRole.FirstBetaProduct => Binary32(cohortAges.FirstBetaProduct),
            OptimizerStateRecordRole.SecondBetaProduct => Binary32(cohortAges.SecondBetaProduct),
            OptimizerStateRecordRole.UpdateCount => new OptimizerStateRecordValues(
                default,
                default,
                cohortAges.UpdateCount,
                OptimizerStateRecordValueKind.Unsigned64
            ),
            _ => TPolicy.SelectOwnedRecordValues(record, payload[record.ParameterIndex]),
        };
        values.RequireFits(record);
        return values;
    }

    /// <summary>The complete little-endian record payload.</summary>
    internal ReadOnlySpan<byte> Encode()
    {
        return kind switch
        {
            OptimizerStateRecordValueKind.Binary32 => OptimizerStateRecordPayload.EncodeBinary32(binary32Values),
            OptimizerStateRecordValueKind.Unsigned8 => unsigned8Values,
            _ => OptimizerStateRecordPayload.EncodeUnsigned64(unsigned64Value),
        };
    }

    /// <summary>Writes the payload bytes that start at byteOffset into destination.</summary>
    internal void Write(ulong byteOffset, Span<byte> destination)
    {
        switch (kind)
        {
            case OptimizerStateRecordValueKind.Binary32:
                TensorPackRecordPayload.WriteBinary32(binary32Values, byteOffset, destination);
                break;
            case OptimizerStateRecordValueKind.Unsigned8:
                TensorPackRecordPayload.WriteUnsigned8(unsigned8Values, byteOffset, destination);
                break;
            default:
                TensorPackRecordPayload.WriteUnsigned64(unsigned64Value, byteOffset, destination);
                break;
        }
    }

    internal static OptimizerStateRecordValues Binary32(ReadOnlySpan<float> values)
    {
        return new OptimizerStateRecordValues(values, default, 0, OptimizerStateRecordValueKind.Binary32);
    }

    internal static OptimizerStateRecordValues Unsigned8(ReadOnlySpan<byte> codes)
    {
        return new OptimizerStateRecordValues(default, codes, 0, OptimizerStateRecordValueKind.Unsigned8);
    }

    private void RequireFits(OptimizerStateRecordDescriptor record)
    {
        (ElementDType dtype, ulong count) = kind switch
        {
            OptimizerStateRecordValueKind.Binary32 => (ElementDType.Binary32, (ulong)binary32Values.Length),
            OptimizerStateRecordValueKind.Unsigned8 => (ElementDType.Unsigned8, (ulong)unsigned8Values.Length),
            _ => (ElementDType.Unsigned64, 1UL),
        };
        if (record.DType != dtype || record.Shape.ElementCount != count)
        {
            throw new OptimizerException("State record values have the wrong dtype or element count.");
        }
    }
}
