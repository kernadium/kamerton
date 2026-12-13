using System;

namespace Kamerton.TensorPack;

internal static class TensorPackFormat
{
    // contract: TENSORPACK-001 fixes these v1 identity, size, and limit values;
    // changing one changes the accepted or emitted wire format.
    internal const string ContractId = "kamerton:tensorpack:1.0";
    internal const int FileHeaderByteCount = 32;
    internal const uint FileFlags = 0;
    internal const ushort MajorVersion = 1;
    internal const int MaximumNameByteCount = 512;
    internal const int MaximumRank = 8;
    internal const string MediaType = "application/vnd.kamerton.tensorpack.v1";
    internal const ushort MinorVersion = 0;
    internal const uint PayloadAlignmentByteCount = 64;
    internal const int TensorRecordHeaderByteCount = 32;

    internal static ReadOnlySpan<byte> Magic => "kamerton_tpk\0\0\0\0"u8;
}
