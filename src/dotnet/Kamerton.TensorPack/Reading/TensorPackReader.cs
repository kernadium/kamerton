using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using Kamerton.Contracts.Semantics;
using Kamerton.TensorPack.Writing;

namespace Kamerton.TensorPack.Reading;

internal sealed class TensorPackReader
{
    private readonly TensorPackAuthenticatedStream input;
    private readonly byte[] previousNameBytes = new byte[TensorPackFormat.MaximumNameByteCount];
    private readonly ulong[] requestedDimensions = new ulong[TensorPackFormat.MaximumRank];
    private readonly string? requestedName;
    private readonly byte[]? requestedNameBytes;
    private readonly TensorPackResourceBudget resourceBudget;
    private ElementDType requestedDType;
    private ulong requestedElementCount;
    private bool requestedFound;
    private ulong requestedPayloadByteCount;
    private int requestedRank;
    private bool hasPreviousName;
    private int previousNameByteCount;
    private ulong totalPayloadByteCount;

    internal TensorPackReader(
        TensorPackAuthenticatedStream input,
        TensorPackResourceBudget resourceBudget,
        string? requestedName,
        byte[]? requestedNameBytes
    )
    {
        this.input = input;
        this.resourceBudget = resourceBudget;
        this.requestedName = requestedName;
        this.requestedNameBytes = requestedNameBytes;
    }

    internal int RequestedBytesWritten { get; private set; }

    internal void ReadRecords(
        List<TensorPackRecord>? retainedRecords,
        Span<byte> requestedPayloadDestination,
        ITensorPackStagedRecordSink? stagedSink
    )
    {
        uint tensorCount = ReadHeader();
        for (uint tensorIndex = 0; tensorIndex < tensorCount; tensorIndex++)
        {
            ReadRecord(retainedRecords, requestedPayloadDestination, stagedSink);
        }
    }

    private uint ReadHeader()
    {
        Span<byte> header = stackalloc byte[TensorPackFormat.FileHeaderByteCount];
        input.ReadRequired(header, "file header");
        return TensorPackReaderValidation.ValidateHeader(header, resourceBudget);
    }

    private void ReadRecord(
        List<TensorPackRecord>? retainedRecords,
        Span<byte> requestedPayloadDestination,
        ITensorPackStagedRecordSink? stagedSink
    )
    {
        Span<byte> header = stackalloc byte[TensorPackFormat.TensorRecordHeaderByteCount];
        input.ReadRequired(header, "tensor record header");
        ushort nameByteCount = BinaryPrimitives.ReadUInt16LittleEndian(header);
        byte rank = header[3];
        TensorPackReaderValidation.ValidateRecordHeader(
            nameByteCount,
            rank,
            BinaryPrimitives.ReadUInt32LittleEndian(header[4..]),
            BinaryPrimitives.ReadUInt32LittleEndian(header[28..])
        );
        ElementDType dtype = TensorPackReaderValidation.ResolveDType(header[2]);
        ulong declaredElementCount = BinaryPrimitives.ReadUInt64LittleEndian(header[8..]);
        ulong payloadByteCount = BinaryPrimitives.ReadUInt64LittleEndian(header[16..]);
        uint expectedCrc32 = BinaryPrimitives.ReadUInt32LittleEndian(header[24..]);
        Span<ulong> dimensions = stackalloc ulong[TensorPackFormat.MaximumRank];
        ReadDimensions(rank, dimensions);
        TensorPackReaderValidation.ValidatePayloadCount(
            dtype,
            dimensions[..rank],
            declaredElementCount,
            payloadByteCount
        );
        Span<byte> nameBuffer = stackalloc byte[TensorPackFormat.MaximumNameByteCount];
        Span<byte> nameBytes = nameBuffer[..nameByteCount];
        input.ReadRequired(nameBytes, "tensor name");
        ValidateNameOrder(nameBytes);
        ConsumePadding();
        ReservePayload(payloadByteCount);
        bool isRequested = requestedNameBytes is not null && nameBytes.SequenceEqual(requestedNameBytes);
        if (retainedRecords is not null)
        {
            ReadAndRetainRecord(retainedRecords, nameBytes, dtype, dimensions[..rank], payloadByteCount, expectedCrc32);
        }
        else if (stagedSink is not null)
        {
            ReadAndStageRecord(
                stagedSink,
                nameBytes,
                dtype,
                dimensions[..rank],
                declaredElementCount,
                payloadByteCount,
                expectedCrc32
            );
        }
        else if (isRequested)
        {
            ReadRequestedPayload(
                dtype,
                dimensions[..rank],
                declaredElementCount,
                payloadByteCount,
                expectedCrc32,
                requestedPayloadDestination
            );
        }
        else
        {
            TensorPackPayloadReader.Read(input, payloadByteCount, expectedCrc32, []);
        }
    }

    private void ReadDimensions(byte rank, Span<ulong> dimensions)
    {
        Span<byte> encodedDimensions = stackalloc byte[sizeof(ulong) * TensorPackFormat.MaximumRank];
        Span<byte> presentDimensions = encodedDimensions[..checked(rank * sizeof(ulong))];
        input.ReadRequired(presentDimensions, "shape dimensions");
        for (int axis = 0; axis < rank; axis++)
        {
            dimensions[axis] = BinaryPrimitives.ReadUInt64LittleEndian(presentDimensions[(axis * sizeof(ulong))..]);
        }
    }

    private void ValidateNameOrder(ReadOnlySpan<byte> nameBytes)
    {
        TensorPackName.ValidateEncoded(nameBytes);
        if (
            hasPreviousName
            && TensorPackName.CompareUnsignedUtf8(previousNameBytes.AsSpan(0, previousNameByteCount), nameBytes) >= 0
        )
        {
            throw new TensorPackFormatException("TensorPack tensor names are not in strict ascending order.");
        }

        nameBytes.CopyTo(previousNameBytes);
        previousNameByteCount = nameBytes.Length;
        hasPreviousName = true;
    }

    private void ConsumePadding()
    {
        ulong remainder = input.Offset % TensorPackFormat.PayloadAlignmentByteCount;
        int paddingByteCount =
            remainder == 0 ? 0 : checked((int)(TensorPackFormat.PayloadAlignmentByteCount - remainder));
        Span<byte> paddingBuffer = stackalloc byte[(int)TensorPackFormat.PayloadAlignmentByteCount];
        Span<byte> padding = paddingBuffer[..paddingByteCount];
        input.ReadRequired(padding, "payload padding");
        foreach (byte value in padding)
        {
            if (value != 0)
            {
                throw new TensorPackFormatException("TensorPack payload padding is nonzero.");
            }
        }
    }

    private void ReservePayload(ulong payloadByteCount)
    {
        try
        {
            ulong nextTotalPayloadByteCount = checked(totalPayloadByteCount + payloadByteCount);
            if (nextTotalPayloadByteCount > resourceBudget.MaximumTotalPayloadByteCount)
            {
                throw new TensorPackFormatException("TensorPack exceeds the total-payload resource budget.");
            }

            input.EnsureRemaining(payloadByteCount, "tensor payload");
            totalPayloadByteCount = nextTotalPayloadByteCount;
        }
        catch (OverflowException error)
        {
            throw new TensorPackFormatException("TensorPack total payload byte count overflows u64.", error);
        }
    }

    private void ReadAndRetainRecord(
        List<TensorPackRecord> retainedRecords,
        ReadOnlySpan<byte> nameBytes,
        ElementDType dtype,
        ReadOnlySpan<ulong> dimensions,
        ulong payloadByteCount,
        uint expectedCrc32
    )
    {
        if (payloadByteCount > int.MaxValue)
        {
            throw new TensorPackConfigurationException(
                "The small-array TensorPack adapter cannot retain this payload extent."
            );
        }

        byte[] payload = new byte[checked((int)payloadByteCount)];
        TensorPackPayloadReader.Read(input, payloadByteCount, expectedCrc32, payload);
        retainedRecords.Add(new TensorPackRecord(TensorPackName.Decode(nameBytes), dtype, dimensions, payload));
    }

    private void ReadAndStageRecord(
        ITensorPackStagedRecordSink stagedSink,
        ReadOnlySpan<byte> nameBytes,
        ElementDType dtype,
        ReadOnlySpan<ulong> dimensions,
        ulong elementCount,
        ulong payloadByteCount,
        uint expectedCrc32
    )
    {
        TensorPackRecordDescriptor descriptor = new(
            TensorPackName.Decode(nameBytes),
            dtype,
            dimensions,
            elementCount,
            payloadByteCount
        );
        using Stream payloadDestination = stagedSink.OpenRecord(descriptor);
        TensorPackPayloadDestination.Validate(payloadDestination);
        TensorPackPayloadReader.Copy(input, payloadByteCount, expectedCrc32, payloadDestination);
    }

    private void ReadRequestedPayload(
        ElementDType dtype,
        ReadOnlySpan<ulong> dimensions,
        ulong elementCount,
        ulong payloadByteCount,
        uint expectedCrc32,
        Span<byte> payloadDestination
    )
    {
        if (payloadByteCount > checked((ulong)payloadDestination.Length))
        {
            throw new TensorPackConfigurationException("The caller-owned TensorPack payload destination is too small.");
        }

        Span<byte> retainedPayload = payloadDestination[..checked((int)payloadByteCount)];
        TensorPackPayloadReader.Read(input, payloadByteCount, expectedCrc32, retainedPayload);
        RequestedBytesWritten = retainedPayload.Length;
        dimensions.CopyTo(requestedDimensions);
        requestedDType = dtype;
        requestedElementCount = elementCount;
        requestedPayloadByteCount = payloadByteCount;
        requestedRank = dimensions.Length;
        requestedFound = true;
    }

    internal TensorPackRecordDescriptor CreateRequestedDescriptor()
    {
        return requestedFound && requestedName is not null
            ? new TensorPackRecordDescriptor(
                requestedName,
                requestedDType,
                requestedDimensions.AsSpan(0, requestedRank),
                requestedElementCount,
                requestedPayloadByteCount
            )
            : throw new KeyNotFoundException($"TensorPack tensor name '{requestedName}' is absent.");
    }
}
