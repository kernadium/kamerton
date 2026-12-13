using System;
using System.IO;
using System.Numerics;
using System.Runtime.InteropServices;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Streams;
using Kamerton.Optimized.Kernels;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Engine;

/// <summary>Streams an immutable engine tensor in its stored dtype without a converted payload copy.</summary>
internal sealed class FloatingTensorRecordSource<TStorage> : ITensorPackRecordSource
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private readonly FloatTensor<TStorage> tensor;
    private readonly ulong[] dimensions;

    internal FloatingTensorRecordSource(string name, FloatTensor<TStorage> tensor)
    {
        Name = name ?? throw new ArgumentNullException(nameof(name));
        this.tensor = tensor ?? throw new ArgumentNullException(nameof(tensor));
        DType = FloatTensor<TStorage>.DataType;
        dimensions = tensor.Shape.Dimensions.ToArray();
        PayloadByteCount = checked(tensor.Shape.ElementCount * (ulong)ElementDTypeContract.GetByteCount(DType));
    }

    public string Name { get; }
    public ElementDType DType { get; }
    public ReadOnlyMemory<ulong> Dimensions => dimensions;
    public ulong PayloadByteCount { get; }

    public Stream OpenPayloadSource()
    {
        return new PayloadStream(tensor, PayloadByteCount);
    }

    private sealed class PayloadStream(FloatTensor<TStorage> tensor, ulong byteCount)
        : BoundedReadOnlyStream(byteCount, enforceDisposed: true)
    {
        public override long Length => checked((long)ByteCount);

        protected override void ReadRange(ulong byteOffset, Span<byte> destination)
        {
            if (typeof(TStorage) == typeof(float))
            {
                TensorPackRecordPayload.WriteBinary32(
                    MemoryMarshal.Cast<TStorage, float>(tensor.Values),
                    byteOffset,
                    destination
                );
            }
            else
            {
                TensorPackRecordPayload.WriteBFloat16(
                    MemoryMarshal.Cast<TStorage, BFloat16>(tensor.Values),
                    byteOffset,
                    destination
                );
            }
        }
    }
}
