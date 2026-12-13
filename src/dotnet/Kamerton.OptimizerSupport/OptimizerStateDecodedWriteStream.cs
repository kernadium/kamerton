using System;
using System.IO;
using Kamerton.Contracts.V1.Streams;
using Kamerton.TensorPack;

namespace Kamerton.OptimizerSupport;

/// <summary>Sequential little-endian decoder writing directly into one typed semantic array.</summary>
internal sealed class OptimizerStateDecodedWriteStream : BoundedWriteOnlyStream
{
    private readonly OptimizerStateDecodedRecord record;

    internal OptimizerStateDecodedWriteStream(OptimizerStateDecodedRecord record, ulong byteCount)
        : base(byteCount)
    {
        this.record = record;
    }

    protected override void WriteRange(ulong byteOffset, ReadOnlySpan<byte> buffer)
    {
        if (record.Binary32Values is not null)
        {
            TensorPackRecordPayload.DecodeBinary32(record.Binary32Values, byteOffset, buffer);
        }
        else if (record.Unsigned8Values is not null)
        {
            TensorPackRecordPayload.CopyUnsigned8(record.Unsigned8Values, byteOffset, buffer);
        }
        else
        {
            record.Unsigned64Value = TensorPackRecordPayload.DecodeUnsigned64(
                record.Unsigned64Value,
                byteOffset,
                buffer
            );
        }
    }

    protected override IOException CreateOverflowException()
    {
        return new IOException("Optimizer-state record exceeds its declared payload extent.");
    }

    protected override IOException CreateUnderwriteException()
    {
        return new IOException("Optimizer-state record ended before its declared payload extent.");
    }

    protected override void OnCompleted()
    {
        record.IsComplete = true;
    }
}
