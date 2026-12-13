using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TensorPack;

namespace Kamerton.Diagnostics;

/// <summary>
/// Uses the existing authenticated TensorPack codec before widening selected fp32 or bf16 comparison values.
/// </summary>
internal static class ComparisonTensorPacks
{
    internal static Dictionary<string, ComparisonTensor> Read(
        SnapshotArtifactSource source,
        Func<string, string> comparisonName
    )
    {
        if (source.ByteCount > TensorPackCodec.TinyAdapterMaximumByteCount)
        {
            throw new ArgumentException(
                "Retained selftest comparison pack exceeds the existing tiny-adapter byte bound."
            );
        }
        long position = source.Source.Position;
        try
        {
            source.Source.Position = 0;
            byte[] bytes = new byte[checked((int)source.ByteCount)];
            source.Source.ReadExactly(bytes);
            return Read(bytes, source.Sha256, comparisonName);
        }
        finally
        {
            source.Source.Position = position;
        }
    }

    internal static Dictionary<string, ComparisonTensor> Read(
        RetainedSelftestArtifact artifact,
        Func<string, string> comparisonName
    )
    {
        return Read(artifact.CopyBytes(), artifact.Identity.Sha256, comparisonName);
    }

    private static Dictionary<string, ComparisonTensor> Read(
        byte[] bytes,
        string sha256,
        Func<string, string> comparisonName
    )
    {
        ulong count = (ulong)bytes.LongLength;
        TensorPackRecord[] records = TensorPackCodec.ReadTensorPack(
            bytes,
            sha256,
            new TensorPackResourceBudget(count, 256, count)
        );
        Dictionary<string, ComparisonTensor> tensors = [with(StringComparer.Ordinal)];
        foreach (TensorPackRecord record in records)
        {
            if (!tensors.TryAdd(comparisonName(record.Name), Decode(record)))
            {
                throw new ArgumentException(
                    "Retained comparison names must map one-to-one from physical tensor records."
                );
            }
        }
        return tensors;
    }

    private static ComparisonTensor Decode(TensorPackRecord record)
    {
        string mode = record.DType switch
        {
            ElementDType.Binary32 => "fp32",
            ElementDType.BFloat16 => "bf16",
            _ => throw new ArgumentException("Retained comparison requires explicit fp32 or bf16 tensor payloads."),
        };
        double[] values = new double[checked((int)record.ElementCount)];
        ushort[]? codes = record.DType == ElementDType.BFloat16 ? new ushort[values.Length] : null;
        for (int index = 0; index < values.Length; index++)
        {
            if (codes is null)
            {
                values[index] = BitConverter.UInt32BitsToSingle(
                    BinaryPrimitives.ReadUInt32LittleEndian(record.Payload[(index * sizeof(float))..])
                );
            }
            else
            {
                codes[index] = BinaryPrimitives.ReadUInt16LittleEndian(record.Payload[(index * sizeof(ushort))..]);
                values[index] = BitConverter.UInt32BitsToSingle((uint)codes[index] << 16);
            }
        }
        return new ComparisonTensor(
            mode,
            new ComparisonSequence<ulong>(record.Dimensions.ToArray()),
            new ComparisonSequence<double>(values),
            codes is null ? null : new ComparisonSequence<ushort>(codes)
        );
    }
}
