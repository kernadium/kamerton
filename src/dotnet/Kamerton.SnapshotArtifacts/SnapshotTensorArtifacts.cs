using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.TensorPack;

namespace Kamerton.SnapshotArtifacts;

/// <summary>
/// Plain report projection of authenticated payload metadata; this DTO grants no byte, configuration or producer
/// authority.
/// </summary>
internal sealed record SnapshotPayload(ArtifactReference Artifact, JsonElement Inventory);

/// <summary>
/// Stages native records and derives the protocol inventory by strictly reading their actual authenticated bytes.
/// </summary>
internal static class SnapshotTensorArtifacts
{
    internal static SnapshotArtifactSource Prepare(IReadOnlyList<ITensorPackRecordSource> records)
    {
        TensorPackResourceBudget budget = Budget(records);
        RunnerTensorPackStage stage = new();
        Stream? source = null;
        try
        {
            TensorPackWriteResult result = TensorPackCodec.WriteTensorPack(stage, records, budget);
            source = stage.OpenStagedSource();
            return SnapshotArtifactSource.Authenticate(source, result.ByteCount, result.Sha256, budget, stage);
        }
        catch
        {
            source?.Dispose();
            stage.Dispose();
            throw;
        }
    }

    internal static string ComputeSha256(IReadOnlyList<ITensorPackRecordSource> records)
    {
        return ComputeIdentity(records).Sha256;
    }

    internal static TensorPackWriteResult ComputeIdentity(IReadOnlyList<ITensorPackRecordSource> records)
    {
        using RunnerTensorPackStage stage = new();
        return TensorPackCodec.WriteTensorPack(stage, records, Budget(records));
    }

    private static TensorPackResourceBudget Budget(IReadOnlyList<ITensorPackRecordSource> records)
    {
        ulong payloadBytes = 0;
        ulong maximumBytes = TensorPackFormat.FileHeaderByteCount;
        foreach (ITensorPackRecordSource record in records)
        {
            payloadBytes = checked(payloadBytes + record.PayloadByteCount);
            maximumBytes = checked(
                maximumBytes
                + record.PayloadByteCount
                + TensorPackFormat.TensorRecordHeaderByteCount
                + (ulong)record.Dimensions.Length * sizeof(ulong)
                + (ulong)Encoding.UTF8.GetByteCount(record.Name)
                + TensorPackFormat.PayloadAlignmentByteCount
                - 1
            );
        }

        return new TensorPackResourceBudget(maximumBytes, checked((uint)records.Count), payloadBytes);
    }

    internal static JsonElement ReadInventory(
        Stream source,
        ulong byteCount,
        string sha256,
        TensorPackResourceBudget budget
    )
    {
        SnapshotInventorySink sink = new(source);
        TensorPackCodec.ReadTensorPack(source, byteCount, sha256, budget, sink);
        return sink.Capture();
    }
}

/// <summary>
/// Observes offsets at the existing reader's payload callback; no alternative TensorPack parser is introduced.
/// </summary>
internal sealed class SnapshotInventorySink : ITensorPackStagedRecordSink
{
    private readonly Stream source;
    private readonly long initialPosition;
    private readonly List<object> records = [];
    private bool committed;

    internal SnapshotInventorySink(Stream source)
    {
        if (!source.CanSeek)
        {
            throw new InvalidOperationException("Snapshot inventory requires a retained seekable source.");
        }

        this.source = source;
        initialPosition = source.Position;
    }

    public Stream OpenRecord(TensorPackRecordDescriptor descriptor)
    {
        records.Add(
            new
            {
                name = descriptor.Name,
                dtype_code = TensorPackDataTypeCode.Encode(descriptor.DType),
                shape_dimensions = descriptor
                    .Dimensions.ToArray()
                    .Select(value => value.ToString(CultureInfo.InvariantCulture))
                    .ToArray(),
                payload_offset_bytes = checked((ulong)(source.Position - initialPosition)).ToString(
                    CultureInfo.InvariantCulture
                ),
                payload_byte_count = descriptor.PayloadByteCount.ToString(CultureInfo.InvariantCulture),
            }
        );
        return Stream.Null;
    }

    public void Commit()
    {
        committed = true;
    }

    public void Abort()
    {
        records.Clear();
        committed = false;
    }

    internal JsonElement Capture()
    {
        return committed
            ? JsonSerializer.SerializeToElement(records)
            : throw new InvalidOperationException("Snapshot inventory is not authenticated.");
    }
}
