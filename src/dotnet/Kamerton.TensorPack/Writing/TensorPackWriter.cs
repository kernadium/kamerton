using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using Kamerton.Contracts.Semantics;
using Kamerton.TensorPack.Reading;

namespace Kamerton.TensorPack.Writing;

internal static class TensorPackWriter
{
    internal static TensorPackWriteResult Write(
        Stream destination,
        IEnumerable<ITensorPackRecordSource> recordSources,
        TensorPackResourceBudget resourceBudget
    )
    {
        ValidateDestination(destination);
        TensorPackWriterPlan prepared = Prepare(recordSources, resourceBudget);
        return WritePrepared(destination, prepared);
    }

    internal static TensorPackWriteResult Write(Stream destination, TensorPackWriterPlan prepared)
    {
        ValidateDestination(destination);
        ArgumentNullException.ThrowIfNull(prepared);
        return WritePrepared(destination, prepared);
    }

    private static TensorPackWriteResult WritePrepared(Stream destination, TensorPackWriterPlan prepared)
    {
        using IncrementalHash digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        ulong offset = 0;
        WriteHeader(destination, digest, checked((uint)prepared.Records.Count), ref offset);
        foreach (TensorPackPreparedRecord record in prepared.Records)
        {
            WriteRecord(destination, digest, record, ref offset);
        }

        return offset == prepared.FileByteCount
            ? new TensorPackWriteResult(offset, Convert.ToHexStringLower(digest.GetHashAndReset()))
            : throw new InvalidOperationException("TensorPack preflight and emitted byte counts disagree.");
    }

    private static void ValidateDestination(Stream destination)
    {
        ArgumentNullException.ThrowIfNull(destination);
        if (!destination.CanWrite)
        {
            throw new TensorPackConfigurationException("TensorPack destination must be writable.");
        }

        if (destination.CanSeek && (destination.Position != 0 || destination.Length != 0))
        {
            throw new TensorPackConfigurationException(
                "TensorPack destination must be empty and positioned at its beginning."
            );
        }
    }

    internal static TensorPackWriterPlan Prepare(
        IEnumerable<ITensorPackRecordSource> recordSources,
        TensorPackResourceBudget resourceBudget
    )
    {
        ArgumentNullException.ThrowIfNull(recordSources);
        ArgumentNullException.ThrowIfNull(resourceBudget);
        List<TensorPackPreparedRecord> ordered = [];
        ulong minimumFileByteCount = TensorPackFormat.FileHeaderByteCount;
        ulong totalPayloadByteCount = 0;
        try
        {
            if (minimumFileByteCount > resourceBudget.MaximumFileByteCount)
            {
                throw new TensorPackConfigurationException("TensorPack file exceeds the writer resource budget.");
            }

            foreach (ITensorPackRecordSource? source in recordSources)
            {
                if (source is null)
                {
                    throw new TensorPackConfigurationException("TensorPack record sources must be nonnull.");
                }

                if (checked((uint)ordered.Count) >= resourceBudget.MaximumTensorCount)
                {
                    throw new TensorPackConfigurationException(
                        "TensorPack tensor count exceeds the writer resource budget."
                    );
                }

                TensorPackPreparedRecord record = PrepareRecord(source);
                minimumFileByteCount = TensorPackWriterExtent.AdmitMinimumRecord(
                    minimumFileByteCount,
                    record.Dimensions.Length,
                    record.NameBytes.Length,
                    record.PayloadByteCount,
                    resourceBudget.MaximumFileByteCount
                );

                totalPayloadByteCount = checked(totalPayloadByteCount + record.PayloadByteCount);
                if (totalPayloadByteCount > resourceBudget.MaximumTotalPayloadByteCount)
                {
                    throw new TensorPackConfigurationException(
                        "TensorPack payloads exceed the writer resource budget."
                    );
                }

                ordered.Add(record);
            }

            OrderAndRejectDuplicates(ordered);
            ulong fileByteCount = CalculateFileByteCount(ordered);
            if (fileByteCount > resourceBudget.MaximumFileByteCount)
            {
                throw new TensorPackConfigurationException("TensorPack file exceeds the writer resource budget.");
            }

            foreach (TensorPackPreparedRecord record in ordered)
            {
                record.PayloadCrc32 = TensorPackRecordSourceReader.ComputeCrc(record.Source, record.PayloadByteCount);
            }

            return new TensorPackWriterPlan(ordered, fileByteCount);
        }
        catch (OverflowException error)
        {
            throw new TensorPackConfigurationException(
                "TensorPack writer extent calculation overflows its checked range.",
                error
            );
        }
    }

    private static TensorPackPreparedRecord PrepareRecord(ITensorPackRecordSource source)
    {
        string name = source.Name;
        ElementDType dtype = source.DType;
        ReadOnlyMemory<ulong> sourceDimensions = source.Dimensions;
        ulong payloadByteCount = source.PayloadByteCount;
        byte[] nameBytes = TensorPackName.Encode(name);
        if (sourceDimensions.Length > TensorPackFormat.MaximumRank)
        {
            throw new TensorPackConfigurationException("TensorPack record source rank exceeds the v1 maximum.");
        }

        ulong[] dimensions = sourceDimensions.ToArray();
        _ = TensorPackDataTypeCode.Encode(dtype);
        ulong elementCount = CheckedElementCount(dimensions);
        ulong expectedPayloadByteCount = checked(
            elementCount * checked((ulong)ElementDTypeContract.GetByteCount(dtype))
        );
        return expectedPayloadByteCount == payloadByteCount
            ? new TensorPackPreparedRecord(source, nameBytes, dtype, dimensions, elementCount, payloadByteCount)
            : throw new TensorPackConfigurationException(
                "TensorPack record source payload count does not match shape and dtype."
            );
    }

    private static ulong CheckedElementCount(ReadOnlySpan<ulong> dimensions)
    {
        ulong elementCount = 1;
        foreach (ulong dimension in dimensions)
        {
            if (dimension == 0)
            {
                throw new TensorPackConfigurationException("TensorPack record source dimensions must be nonzero.");
            }

            elementCount = checked(elementCount * dimension);
        }

        return elementCount;
    }

    private static void OrderAndRejectDuplicates(List<TensorPackPreparedRecord> ordered)
    {
        ordered.Sort(static (left, right) => TensorPackName.CompareUnsignedUtf8(left.NameBytes, right.NameBytes));
        for (int recordIndex = 1; recordIndex < ordered.Count; recordIndex++)
        {
            if (
                TensorPackName.CompareUnsignedUtf8(ordered[recordIndex - 1].NameBytes, ordered[recordIndex].NameBytes)
                == 0
            )
            {
                throw new TensorPackConfigurationException("Duplicate TensorPack tensor names are forbidden.");
            }
        }
    }

    private static ulong CalculateFileByteCount(IReadOnlyList<TensorPackPreparedRecord> records)
    {
        ulong offset = TensorPackFormat.FileHeaderByteCount;
        foreach (TensorPackPreparedRecord record in records)
        {
            offset = checked(offset + TensorPackFormat.TensorRecordHeaderByteCount);
            offset = checked(offset + checked((ulong)record.Dimensions.Length * sizeof(ulong)));
            offset = checked(offset + checked((ulong)record.NameBytes.Length));
            offset = checked(offset + PaddingByteCount(offset));
            offset = checked(offset + record.PayloadByteCount);
        }

        return offset;
    }

    private static ulong PaddingByteCount(ulong offset)
    {
        ulong remainder = offset % TensorPackFormat.PayloadAlignmentByteCount;
        return remainder == 0 ? 0 : TensorPackFormat.PayloadAlignmentByteCount - remainder;
    }

    private static void WriteHeader(Stream destination, IncrementalHash digest, uint tensorCount, ref ulong offset)
    {
        Span<byte> header = stackalloc byte[TensorPackFormat.FileHeaderByteCount];
        header.Clear();
        TensorPackFormat.Magic.CopyTo(header);
        BinaryPrimitives.WriteUInt16LittleEndian(header[16..], TensorPackFormat.MajorVersion);
        BinaryPrimitives.WriteUInt16LittleEndian(header[18..], TensorPackFormat.MinorVersion);
        BinaryPrimitives.WriteUInt32LittleEndian(header[20..], tensorCount);
        BinaryPrimitives.WriteUInt32LittleEndian(header[24..], TensorPackFormat.PayloadAlignmentByteCount);
        BinaryPrimitives.WriteUInt32LittleEndian(header[28..], TensorPackFormat.FileFlags);
        WriteBytes(destination, digest, header, ref offset);
    }

    private static void WriteRecord(
        Stream destination,
        IncrementalHash digest,
        TensorPackPreparedRecord record,
        ref ulong offset
    )
    {
        Span<byte> header = stackalloc byte[TensorPackFormat.TensorRecordHeaderByteCount];
        header.Clear();
        BinaryPrimitives.WriteUInt16LittleEndian(header, checked((ushort)record.NameBytes.Length));
        header[2] = TensorPackDataTypeCode.Encode(record.DType);
        header[3] = checked((byte)record.Dimensions.Length);
        BinaryPrimitives.WriteUInt64LittleEndian(header[8..], record.ElementCount);
        BinaryPrimitives.WriteUInt64LittleEndian(header[16..], record.PayloadByteCount);
        BinaryPrimitives.WriteUInt32LittleEndian(header[24..], record.PayloadCrc32);
        WriteBytes(destination, digest, header, ref offset);
        Span<byte> encodedDimension = stackalloc byte[sizeof(ulong)];
        foreach (ulong dimension in record.Dimensions)
        {
            BinaryPrimitives.WriteUInt64LittleEndian(encodedDimension, dimension);
            WriteBytes(destination, digest, encodedDimension, ref offset);
        }

        WriteBytes(destination, digest, record.NameBytes, ref offset);
        WritePadding(destination, digest, ref offset);
        TensorPackRecordSourceReader.CopyVerified(
            record.Source,
            record.PayloadByteCount,
            record.PayloadCrc32,
            destination,
            digest,
            ref offset
        );
    }

    private static void WritePadding(Stream destination, IncrementalHash digest, ref ulong offset)
    {
        int paddingByteCount = checked((int)PaddingByteCount(offset));
        Span<byte> padding = stackalloc byte[paddingByteCount];
        padding.Clear();
        WriteBytes(destination, digest, padding, ref offset);
    }

    private static void WriteBytes(
        Stream destination,
        IncrementalHash digest,
        ReadOnlySpan<byte> bytes,
        ref ulong offset
    )
    {
        destination.Write(bytes);
        digest.AppendData(bytes);
        offset = checked(offset + checked((ulong)bytes.Length));
    }
}
