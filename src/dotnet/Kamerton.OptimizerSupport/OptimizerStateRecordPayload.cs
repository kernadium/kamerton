using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.OptimizerSupport;

/// <summary>Owns exact little-endian payload conversion for optimizer-state records.</summary>
internal static class OptimizerStateRecordPayload
{
    internal static byte[] EncodeBinary32(ReadOnlySpan<float> values)
    {
        byte[] payload = OptimizerArrayAllocation.Allocate<byte>(
            checked((ulong)values.Length * sizeof(float)),
            "binary32 record payload"
        );
        TensorPackRecordPayload.EncodeBinary32(values, payload);
        return payload;
    }

    internal static byte[] EncodeUnsigned64(ulong value)
    {
        byte[] payload = new byte[sizeof(ulong)];
        TensorPackRecordPayload.EncodeUnsigned64(value, payload);
        return payload;
    }

    internal static float[] DecodeBinary32(TensorPackRecord record)
    {
        ArgumentNullException.ThrowIfNull(record);
        if (record.DType != ElementDType.Binary32 || record.Payload.Length % sizeof(float) != 0)
        {
            throw new OptimizerException("Optimizer-state record is not an exact binary32 payload.");
        }

        int valueCount = record.Payload.Length / sizeof(float);
        float[] values = OptimizerArrayAllocation.Allocate<float>((ulong)valueCount, "decoded binary32 record");
        TensorPackRecordPayload.DecodeBinary32(record.Payload, values);
        return values;
    }

    internal static byte[] DecodeUnsigned8(TensorPackRecord record)
    {
        ArgumentNullException.ThrowIfNull(record);
        if (record.DType != ElementDType.Unsigned8)
        {
            throw new OptimizerException("Optimizer-state record is not an exact unsigned8 payload.");
        }

        byte[] values = OptimizerArrayAllocation.Allocate<byte>(
            (ulong)record.Payload.Length,
            "decoded unsigned8 record"
        );
        record.Payload.CopyTo(values);
        return values;
    }

    internal static ulong DecodeUnsigned64(TensorPackRecord record)
    {
        ArgumentNullException.ThrowIfNull(record);
        return record.DType == ElementDType.Unsigned64 && record.Payload.Length == sizeof(ulong)
            ? TensorPackRecordPayload.DecodeUnsigned64(record.Payload)
            : throw new OptimizerException("Optimizer-state record is not an exact unsigned64 scalar payload.");
    }
}
