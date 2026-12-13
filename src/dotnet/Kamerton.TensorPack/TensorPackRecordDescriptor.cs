using System;
using Kamerton.Contracts.Semantics;

namespace Kamerton.TensorPack;

/// <summary>Describes one authenticated record whose payload remains caller-owned.</summary>
internal sealed class TensorPackRecordDescriptor
{
    private readonly ulong[] dimensions;

    internal TensorPackRecordDescriptor(
        string name,
        ElementDType dtype,
        ReadOnlySpan<ulong> dimensions,
        ulong elementCount,
        ulong payloadByteCount
    )
    {
        Name = name;
        DType = dtype;
        this.dimensions = dimensions.ToArray();
        ElementCount = elementCount;
        PayloadByteCount = payloadByteCount;
    }

    internal ElementDType DType { get; }

    internal ReadOnlySpan<ulong> Dimensions => dimensions;

    internal ulong ElementCount { get; }

    internal string Name { get; }

    internal ulong PayloadByteCount { get; }
}
