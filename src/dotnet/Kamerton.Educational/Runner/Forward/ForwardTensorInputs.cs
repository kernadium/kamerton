using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.TensorPack;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;

namespace Kamerton.Educational.Runner.Forward;

/// <summary>One exact source record, derived from the admitted model and workload before decoding.</summary>
internal sealed record ForwardInputRecord(string Name, TensorShape Shape, ElementDType DType);

/// <summary>Authenticates the complete physical TensorPack before exposing any private graph input.</summary>
internal static class ForwardTensorInputs
{
    internal static Dictionary<string, TensorView> ReadParameters(
        string requestPath,
        ArtifactReference artifact,
        ModelConfiguration model
    )
    {
        using Stream source = Open(requestPath, artifact);
        return ReadParameters(source, ByteCount(artifact), artifact.Sha256, model);
    }

    internal static Dictionary<string, TensorView> ReadParameters(
        Stream source,
        ulong byteCount,
        string sha256,
        ModelConfiguration model
    )
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        ForwardInputRecord[] records = new ForwardInputRecord[plan.Count];
        for (int index = 0; index < records.Length; index++)
        {
            records[index] = new ForwardInputRecord(
                plan[index].Name.CanonicalName,
                plan[index].Shape,
                ElementDType.Binary32
            );
        }

        return Read(source, byteCount, sha256, records);
    }

    internal static TensorView ReadBatch(
        string requestPath,
        ArtifactReference artifact,
        ModelConfiguration model,
        WorkloadConfiguration workload,
        string? logicalRole = null
    )
    {
        using Stream source = Open(requestPath, artifact);
        return ReadBatch(source, ByteCount(artifact), artifact.Sha256, logicalRole ?? artifact.Name, model, workload);
    }

    internal static TensorView ReadBatch(
        Stream source,
        ulong byteCount,
        string sha256,
        string role,
        ModelConfiguration model,
        WorkloadConfiguration workload
    )
    {
        bool input = role == "input";
        bool classes = !input && workload.LossIdentity == LossIdentity.SoftmaxCrossEntropy;
        TensorShape shape = classes
            ? new TensorShape([(ulong)workload.BatchSize])
            : new TensorShape([(ulong)workload.BatchSize, (ulong)(input ? model.InputWidth : model.OutputWidth)]);
        ForwardInputRecord expected = new(role, shape, classes ? ElementDType.Unsigned32 : ElementDType.Binary32);
        return Read(source, byteCount, sha256, [expected])[role];
    }

    private static FileStream Open(string requestPath, ArtifactReference artifact)
    {
        string directory = Path.GetDirectoryName(Path.GetFullPath(requestPath))!;
        string path = Path.GetFullPath(artifact.Path, directory);
        return File.OpenRead(path);
    }

    private static ulong ByteCount(ArtifactReference artifact)
    {
        return ulong.Parse(artifact.ByteCount, CultureInfo.InvariantCulture);
    }

    internal static Dictionary<string, TensorView> Read(
        Stream stream,
        ulong byteCount,
        string sha256,
        ForwardInputRecord[] records
    )
    {
        Array.Sort(records, static (left, right) => string.CompareOrdinal(left.Name, right.Name));
        ForwardInputSink sink = new(records);
        TensorPackCodec.ReadTensorPack(stream, byteCount, sha256, Budget(records), sink);
        return sink.Decode();
    }

    private static TensorPackResourceBudget Budget(ForwardInputRecord[] records)
    {
        ulong payloadBytes = 0;
        ulong fileBytes = TensorPackFormat.FileHeaderByteCount;
        foreach (ForwardInputRecord record in records)
        {
            // Source tensors and native cache records retain their exact lane widths; each CLR allocation must fit int.
            ulong payload = checked(record.Shape.ElementCount * (ulong)ElementDTypeContract.GetByteCount(record.DType));
            if (payload > int.MaxValue)
            {
                throw new ArgumentException("A forward source record exceeds the bounded CLR payload allocation.");
            }

            payloadBytes = checked(payloadBytes + payload);
            fileBytes = checked(
                fileBytes
                + payload
                + TensorPackFormat.TensorRecordHeaderByteCount
                + (ulong)record.Shape.Rank * sizeof(ulong)
                + (ulong)Encoding.UTF8.GetByteCount(record.Name)
                + TensorPackFormat.PayloadAlignmentByteCount
                - 1
            );
        }

        return new TensorPackResourceBudget(fileBytes, checked((uint)records.Length), payloadBytes);
    }
}

/// <summary>
/// Private, exact-inventory staging; no tensor is decoded until complete-file authentication commits.
/// </summary>
internal sealed class ForwardInputSink : ITensorPackStagedRecordSink
{
    private readonly ForwardInputRecord[] records;
    private readonly byte[]?[] payloads;
    private int next;
    private bool committed;

    internal ForwardInputSink(ForwardInputRecord[] records)
    {
        this.records = records;
        payloads = new byte[records.Length][];
    }

    public Stream OpenRecord(TensorPackRecordDescriptor descriptor)
    {
        if (next >= records.Length)
        {
            throw new ArgumentException("The graph source contains an unexpected record.");
        }

        ForwardInputRecord expected = records[next];
        if (
            !string.Equals(descriptor.Name, expected.Name, StringComparison.Ordinal)
            || descriptor.DType != expected.DType
            || !descriptor.Dimensions.SequenceEqual(expected.Shape.Dimensions)
        )
        {
            throw new ArgumentException(
                "The graph source name, dtype or shape does not match the admitted configuration."
            );
        }

        byte[] payload = new byte[checked((int)descriptor.PayloadByteCount)];
        payloads[next++] = payload;
        MemoryStream destination = new(payload, writable: true);
        destination.SetLength(0);
        return destination;
    }

    public void Commit()
    {
        if (next != records.Length)
        {
            throw new ArgumentException("The graph source record inventory is incomplete.");
        }

        committed = true;
    }

    public void Abort()
    {
        Array.Clear(payloads);
        committed = false;
    }

    internal Dictionary<string, TensorView> Decode()
    {
        if (!committed)
        {
            throw new InvalidOperationException("Graph input must authenticate before decoding.");
        }

        Dictionary<string, TensorView> tensors = [with(StringComparer.Ordinal)];
        for (int index = 0; index < records.Length; index++)
        {
            ForwardInputRecord record = records[index];
            byte[] payload = payloads[index]!;
            TensorView tensor = record.DType switch
            {
                ElementDType.Binary32 => DecodeFloating(record, payload),
                ElementDType.BFloat16 => DecodeBFloat16(record, payload),
                ElementDType.Unsigned32 => DecodeClasses(record, payload),
                ElementDType.Unsigned8 => TensorView.AdmitContiguous(payload, record.Shape, record.DType),
                _ => throw new InvalidOperationException(
                    "The graph artifact decoder received an unsupported expected dtype."
                ),
            };
            tensors.Add(record.Name, tensor);
        }

        return tensors;
    }

    private static TensorView DecodeFloating(ForwardInputRecord record, byte[] payload)
    {
        float[] values = new float[checked((int)record.Shape.ElementCount)];
        TensorPackRecordPayload.DecodeBinary32(payload, values);
        foreach (float value in values)
        {
            DataTypeOperations.ValidateFinite(value, record.Name);
        }

        return TensorView.AdmitContiguous(values, record.Shape, record.DType);
    }

    private static TensorView DecodeClasses(ForwardInputRecord record, byte[] payload)
    {
        uint[] values = new uint[checked((int)record.Shape.ElementCount)];
        for (int index = 0; index < values.Length; index++)
        {
            values[index] = BinaryPrimitives.ReadUInt32LittleEndian(payload.AsSpan(index * sizeof(uint), sizeof(uint)));
        }

        return TensorView.AdmitContiguous(values, record.Shape, record.DType);
    }

    private static TensorView DecodeBFloat16(ForwardInputRecord record, byte[] payload)
    {
        BFloat16[] values = new BFloat16[checked((int)record.Shape.ElementCount)];
        for (int index = 0; index < values.Length; index++)
        {
            ushort bits = BinaryPrimitives.ReadUInt16LittleEndian(
                payload.AsSpan(index * sizeof(ushort), sizeof(ushort))
            );
            DataTypeOperations.ValidateFiniteBFloat16Bits(bits, record.Name);
            values[index] = BitConverter.UInt16BitsToBFloat16(bits);
        }

        return TensorView.AdmitContiguous(values, record.Shape, record.DType);
    }
}
