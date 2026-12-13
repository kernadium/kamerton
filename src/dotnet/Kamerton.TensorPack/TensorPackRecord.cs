using System;
using System.IO;
using Kamerton.Contracts.Semantics;

namespace Kamerton.TensorPack;

internal sealed class TensorPackRecord : IEquatable<TensorPackRecord>, ITensorPackRecordSource
{
    private readonly ulong[] dimensions;
    private readonly byte[] nameBytes;
    private readonly byte[] payload;

    internal TensorPackRecord(
        string name,
        ElementDType dtype,
        ReadOnlySpan<ulong> dimensions,
        ReadOnlySpan<byte> payload
    )
    {
        nameBytes = TensorPackName.Encode(name);
        if (dimensions.Length > TensorPackFormat.MaximumRank)
        {
            throw new TensorPackConfigurationException("Tensor rank exceeds the v1 maximum.");
        }

        ulong elementCount = CheckedElementCount(dimensions);
        ulong expectedPayloadByteCount;
        try
        {
            expectedPayloadByteCount = checked(elementCount * checked((ulong)ElementDTypeContract.GetByteCount(dtype)));
        }
        catch (OverflowException error)
        {
            throw new TensorPackConfigurationException("Tensor payload byte count overflows u64.", error);
        }

        if (expectedPayloadByteCount != (ulong)payload.Length)
        {
            throw new TensorPackConfigurationException("Tensor payload byte count does not match shape and dtype.");
        }

        Name = name;
        DType = dtype;
        this.dimensions = dimensions.ToArray();
        this.payload = payload.ToArray();
        ElementCount = elementCount;
    }

    internal ElementDType DType { get; }

    internal ReadOnlySpan<ulong> Dimensions => dimensions;

    internal ulong ElementCount { get; }

    internal string Name { get; }

    internal ReadOnlySpan<byte> NameBytes => nameBytes;

    internal ReadOnlySpan<byte> Payload => payload;

    ElementDType ITensorPackRecordSource.DType => DType;

    ReadOnlyMemory<ulong> ITensorPackRecordSource.Dimensions => dimensions;

    string ITensorPackRecordSource.Name => Name;

    ulong ITensorPackRecordSource.PayloadByteCount => checked((ulong)payload.Length);

    Stream ITensorPackRecordSource.OpenPayloadSource()
    {
        return new MemoryStream(payload, writable: false);
    }

    public bool Equals(TensorPackRecord? other)
    {
        return other is not null
            && DType == other.DType
            && string.Equals(Name, other.Name, StringComparison.Ordinal)
            && dimensions.AsSpan().SequenceEqual(other.dimensions)
            && payload.AsSpan().SequenceEqual(other.payload);
    }

    public override bool Equals(object? obj)
    {
        return obj is TensorPackRecord other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(Name, StringComparer.Ordinal);
        hash.Add(DType);
        foreach (ulong dimension in dimensions)
        {
            hash.Add(dimension);
        }

        foreach (byte value in payload)
        {
            hash.Add(value);
        }

        return hash.ToHashCode();
    }

    public static bool operator ==(TensorPackRecord? left, TensorPackRecord? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(TensorPackRecord? left, TensorPackRecord? right)
    {
        return !(left == right);
    }

    private static ulong CheckedElementCount(ReadOnlySpan<ulong> dimensions)
    {
        try
        {
            ulong elementCount = 1;
            foreach (ulong dimension in dimensions)
            {
                if (dimension == 0)
                {
                    throw new TensorPackConfigurationException("Every non-scalar tensor dimension must be nonzero.");
                }

                elementCount = checked(elementCount * dimension);
            }

            return elementCount;
        }
        catch (OverflowException error)
        {
            throw new TensorPackConfigurationException("Tensor shape element count overflows u64.", error);
        }
    }
}
