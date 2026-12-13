using System;
using System.IO;
using Kamerton.Contracts.Semantics;

namespace Kamerton.TensorPack;

/// <summary>Provides bounded metadata and a stable, independently reopenable payload source.</summary>
internal interface ITensorPackRecordSource
{
    ElementDType DType { get; }

    ReadOnlyMemory<ulong> Dimensions { get; }

    string Name { get; }

    ulong PayloadByteCount { get; }

    /// <summary>Opens the complete payload at offset zero; each call returns a fresh readable source.</summary>
    Stream OpenPayloadSource();
}
