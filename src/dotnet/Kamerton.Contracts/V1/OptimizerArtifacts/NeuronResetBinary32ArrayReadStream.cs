using System;
using Kamerton.Contracts.V1.Streams;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Forward-only canonical little-endian encoding of captured binary32 values.</summary>
internal sealed class NeuronResetBinary32ArrayReadStream : BoundedReadOnlyStream
{
    private readonly float[] values;

    internal NeuronResetBinary32ArrayReadStream(float[] values, ulong byteCount)
        : base(byteCount, enforceDisposed: true)
    {
        this.values = values ?? throw new ArgumentNullException(nameof(values));
    }

    public override void Flush()
    {
        ObjectDisposedException.ThrowIf(IsDisposed, this);
    }

    protected override void ReadRange(ulong byteOffset, Span<byte> destination)
    {
        for (int destinationIndex = 0; destinationIndex < destination.Length; destinationIndex++)
        {
            ulong sourceOffset = byteOffset + checked((ulong)destinationIndex);
            int valueIndex = checked((int)(sourceOffset / sizeof(float)));
            int byteIndex = checked((int)(sourceOffset % sizeof(float)));
            uint bits = unchecked((uint)BitConverter.SingleToInt32Bits(values[valueIndex]));
            destination[destinationIndex] = (byte)((bits >> (byteIndex * 8)) & 0xffU);
        }
    }
}
