using System.Collections.Generic;
using Kamerton.Contracts.Semantics;

namespace Kamerton.TensorPack.Writing;

/// <summary>Owns bounded metadata and CRCs admitted before private staging opens.</summary>
internal sealed record TensorPackWriterPlan(List<TensorPackPreparedRecord> Records, ulong FileByteCount);

/// <summary>Captures one stable record description while its payload remains reopenable.</summary>
internal sealed class TensorPackPreparedRecord(
    ITensorPackRecordSource source,
    byte[] nameBytes,
    ElementDType dtype,
    ulong[] dimensions,
    ulong elementCount,
    ulong payloadByteCount
)
{
    internal ElementDType DType { get; } = dtype;

    internal ulong[] Dimensions { get; } = dimensions;

    internal ulong ElementCount { get; } = elementCount;

    internal byte[] NameBytes { get; } = nameBytes;

    internal ulong PayloadByteCount { get; } = payloadByteCount;

    internal uint PayloadCrc32 { get; set; }

    internal ITensorPackRecordSource Source { get; } = source;
}
