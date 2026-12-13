using System;
using System.Collections.Generic;
using System.IO;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Streams;
using Kamerton.Educational.DataType;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Engine.Parameter;

/// <summary>Creates stable reopenable TensorPack records over an immutable registry snapshot.</summary>
internal static class ParameterRegistryRecordSources
{
    internal static IReadOnlyList<ITensorPackRecordSource> Create(ParameterRegistry parameters)
    {
        ArgumentNullException.ThrowIfNull(parameters);
        ITensorPackRecordSource[] records = new ITensorPackRecordSource[parameters.Count];
        for (int parameterIndex = 0; parameterIndex < records.Length; parameterIndex++)
        {
            records[parameterIndex] = new ParameterRegistryRecordSource(parameters[parameterIndex]);
        }

        return records;
    }
}

/// <summary>One canonical fp32 parameter record encoded on demand.</summary>
internal sealed class ParameterRegistryRecordSource : ITensorPackRecordSource
{
    private readonly ParameterRegistryEntry entry;
    private readonly ulong[] dimensions;

    internal ParameterRegistryRecordSource(ParameterRegistryEntry entry)
    {
        this.entry = entry ?? throw new ArgumentNullException(nameof(entry));
        if (entry.Tensor.ElementDType != ElementDType.Binary32)
        {
            throw new EngineStateException("Engine checkpoints require fp32 master parameters.");
        }

        dimensions = entry.Tensor.Shape.Dimensions.ToArray();
        PayloadByteCount = checked(entry.Tensor.Shape.ElementCount * sizeof(float));
    }

    public ElementDType DType => ElementDType.Binary32;

    public ReadOnlyMemory<ulong> Dimensions => dimensions;

    public string Name => entry.Name.CanonicalName;

    public ulong PayloadByteCount { get; }

    public Stream OpenPayloadSource()
    {
        return new ParameterRegistryPayloadReadStream(entry.Tensor, PayloadByteCount);
    }
}

/// <summary>Forward-only little-endian view over one stable fp32 parameter array.</summary>
internal sealed class ParameterRegistryPayloadReadStream : BoundedReadOnlyStream
{
    private readonly TensorView tensor;

    internal ParameterRegistryPayloadReadStream(TensorView tensor, ulong byteCount)
        : base(byteCount, enforceDisposed: false)
    {
        this.tensor = tensor ?? throw new ArgumentNullException(nameof(tensor));
    }

    protected override void ReadRange(ulong byteOffset, Span<byte> destination)
    {
        try
        {
            ReadOnlySpan<float> values = tensor.GetReadOnlyStorage<float>();
            for (int destinationIndex = 0; destinationIndex < destination.Length; destinationIndex++)
            {
                ulong sourceOffset = byteOffset + checked((ulong)destinationIndex);
                int valueIndex = checked((int)(sourceOffset / sizeof(float)));
                int byteIndex = checked((int)(sourceOffset % sizeof(float)));
                uint bits = BitConverter.SingleToUInt32Bits(values[valueIndex]);
                destination[destinationIndex] = (byte)((bits >> (byteIndex * 8)) & byte.MaxValue);
            }
        }
        catch (OverflowException error)
        {
            throw new EngineStateException(
                $"Engine-state payload stream overflowed at byte {byteOffset} of {ByteCount}.",
                error
            );
        }
    }
}
