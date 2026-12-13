using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Runtime.InteropServices;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Engine.Cache;

/// <summary>Private bounded staging over the shared authenticated TensorPack reader.</summary>
internal sealed class OptimizedCacheRecordSink : ITensorPackStagedRecordSink
{
    private readonly OptimizedCacheLayout layout;
    private readonly Dictionary<string, byte[]> records = [with(StringComparer.Ordinal)];
    private readonly Dictionary<string, object> tensors = [with(StringComparer.Ordinal)];
    private bool committed;

    internal OptimizedCacheRecordSink(OptimizedCacheLayout layout)
    {
        this.layout = layout;
    }

    public Stream OpenRecord(TensorPackRecordDescriptor descriptor)
    {
        if (
            committed
            || !layout.Records.TryGetValue(descriptor.Name, out (ElementDType DType, TensorShape Shape) expected)
            || descriptor.DType != expected.DType
            || !expected.Shape.Dimensions.SequenceEqual(descriptor.Dimensions)
            || descriptor.PayloadByteCount
                != checked(expected.Shape.ElementCount * (ulong)ElementDTypeContract.GetByteCount(expected.DType))
        )
        {
            throw new ArgumentException("Native cache record differs from the complete typed inventory.");
        }

        // Implementation resource bound: each staged native record must fit one CLR byte array.
        byte[] bytes = new byte[checked((int)descriptor.PayloadByteCount)];
        if (!records.TryAdd(descriptor.Name, bytes))
        {
            throw new ArgumentException("Native cache contains a duplicate record.");
        }

        MemoryStream destination = new(bytes, writable: true);
        destination.SetLength(0);
        return destination;
    }

    public void Commit()
    {
        if (committed || records.Count != layout.Records.Count)
        {
            throw new ArgumentException("Native cache inventory is incomplete.");
        }

        foreach ((string name, ReadOnlyMemory<byte> expected) in layout.Metadata)
        {
            if (!records[name].AsSpan().SequenceEqual(expected.Span))
            {
                throw new ArgumentException($"Native cache identity differs: {name}.");
            }
        }

        committed = true;
    }

    public void Abort()
    {
        records.Clear();
        tensors.Clear();
        committed = false;
    }

    internal FloatTensor<TStorage> Tensor<TStorage>(string name)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        if (!committed)
        {
            throw new InvalidOperationException("Native cache bytes have not authenticated.");
        }

        (ElementDType dtype, TensorShape shape) = layout.Records[name];
        if (dtype != FloatTensor<TStorage>.DataType)
        {
            throw new ArgumentException("Native cache storage dtype differs.");
        }

        if (tensors.TryGetValue(name, out object? decoded))
        {
            return (FloatTensor<TStorage>)decoded;
        }

        TStorage[] values = new TStorage[checked((int)shape.ElementCount)];
        if (typeof(TStorage) == typeof(float))
        {
            TensorPackRecordPayload.DecodeBinary32(records[name], MemoryMarshal.Cast<TStorage, float>(values));
        }
        else
        {
            Span<BFloat16> stored = MemoryMarshal.Cast<TStorage, BFloat16>(values);
            for (int index = 0; index < stored.Length; index++)
            {
                stored[index] = BitConverter.UInt16BitsToBFloat16(
                    BinaryPrimitives.ReadUInt16LittleEndian(records[name].AsSpan(index * sizeof(ushort)))
                );
            }
        }

        FloatTensor<TStorage> tensor = FloatTensor<TStorage>.TakeOwnership(values, shape, name);
        tensors.Add(name, tensor);
        records.Remove(name);
        return tensor;
    }

    internal void ValidateTensors()
    {
        foreach ((string name, (ElementDType dtype, TensorShape _)) in layout.Records)
        {
            if (dtype == ElementDType.Binary32)
            {
                _ = Tensor<float>(name);
            }
            else if (dtype == ElementDType.BFloat16)
            {
                _ = Tensor<BFloat16>(name);
            }
        }
    }
}
