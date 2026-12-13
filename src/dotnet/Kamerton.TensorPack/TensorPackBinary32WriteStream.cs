using System;
using System.IO;
using Kamerton.Contracts.V1.Streams;

namespace Kamerton.TensorPack;

/// <summary>Sequential little-endian decoder writing one binary32 record payload into a private array.</summary>
/// <remarks>The record label names the caller's record kind in its extent refusals.</remarks>
internal sealed class TensorPackBinary32WriteStream : BoundedWriteOnlyStream
{
    private readonly float[] destination;
    private readonly string recordLabel;

    internal TensorPackBinary32WriteStream(float[] destination, ulong byteCount, string recordLabel)
        : base(byteCount)
    {
        this.destination = destination ?? throw new ArgumentNullException(nameof(destination));
        this.recordLabel = recordLabel ?? throw new ArgumentNullException(nameof(recordLabel));
    }

    protected override void WriteRange(ulong byteOffset, ReadOnlySpan<byte> buffer)
    {
        TensorPackRecordPayload.DecodeBinary32(destination, byteOffset, buffer);
    }

    protected override IOException CreateOverflowException()
    {
        return new IOException($"{recordLabel} record exceeds its declared payload extent.");
    }

    protected override IOException CreateUnderwriteException()
    {
        return new IOException($"{recordLabel} record ended before its declared payload extent.");
    }
}
