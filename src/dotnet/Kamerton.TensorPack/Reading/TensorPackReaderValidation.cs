using System;
using System.Buffers.Binary;
using Kamerton.Contracts.Semantics;

namespace Kamerton.TensorPack.Reading;

internal static class TensorPackReaderValidation
{
    internal static uint ValidateHeader(ReadOnlySpan<byte> header, TensorPackResourceBudget resourceBudget)
    {
        bool canonical =
            header[..16].SequenceEqual(TensorPackFormat.Magic)
            && BinaryPrimitives.ReadUInt16LittleEndian(header[16..]) == TensorPackFormat.MajorVersion
            && BinaryPrimitives.ReadUInt16LittleEndian(header[18..]) == TensorPackFormat.MinorVersion
            && BinaryPrimitives.ReadUInt32LittleEndian(header[24..]) == TensorPackFormat.PayloadAlignmentByteCount
            && BinaryPrimitives.ReadUInt32LittleEndian(header[28..]) == TensorPackFormat.FileFlags;
        if (!canonical)
        {
            throw new TensorPackFormatException(
                "TensorPack magic, version, alignment, or file flags are noncanonical."
            );
        }

        uint tensorCount = BinaryPrimitives.ReadUInt32LittleEndian(header[20..]);
        return tensorCount <= resourceBudget.MaximumTensorCount
            ? tensorCount
            : throw new TensorPackFormatException("TensorPack tensor count exceeds the resource budget.");
    }

    internal static ElementDType ResolveDType(byte code)
    {
        return TensorPackDataTypeCode.TryDecode(code, out ElementDType dtype)
            ? dtype
            : throw new TensorPackFormatException("TensorPack dtype code is unknown.");
    }

    internal static void ValidateRecordHeader(ushort nameByteCount, byte rank, uint recordFlags, uint reserved)
    {
        if (
            nameByteCount is < 1 or > TensorPackFormat.MaximumNameByteCount
            || rank > TensorPackFormat.MaximumRank
            || recordFlags != 0
            || reserved != 0
        )
        {
            throw new TensorPackFormatException("TensorPack name count, rank, flags, or reserved bits are invalid.");
        }
    }

    internal static void ValidatePayloadCount(
        ElementDType dtype,
        ReadOnlySpan<ulong> dimensions,
        ulong declaredElementCount,
        ulong payloadByteCount
    )
    {
        try
        {
            ulong elementCount = 1;
            foreach (ulong dimension in dimensions)
            {
                if (dimension == 0)
                {
                    throw new TensorPackFormatException("TensorPack non-scalar dimensions must be nonzero.");
                }

                elementCount = checked(elementCount * dimension);
            }

            ulong expectedPayloadByteCount = checked(
                elementCount * checked((ulong)ElementDTypeContract.GetByteCount(dtype))
            );
            if (elementCount != declaredElementCount || expectedPayloadByteCount != payloadByteCount)
            {
                throw new TensorPackFormatException(
                    "TensorPack element or payload count does not match shape and dtype."
                );
            }
        }
        catch (OverflowException error)
        {
            throw new TensorPackFormatException("TensorPack shape or payload count overflows u64.", error);
        }
    }
}
