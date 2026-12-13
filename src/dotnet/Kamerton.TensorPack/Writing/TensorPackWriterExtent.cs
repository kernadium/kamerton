namespace Kamerton.TensorPack.Writing;

internal static class TensorPackWriterExtent
{
    internal static ulong AdmitMinimumRecord(
        ulong currentFileByteCount,
        int rank,
        int nameByteCount,
        ulong payloadByteCount,
        ulong maximumFileByteCount
    )
    {
        ulong nextFileByteCount = checked(
            currentFileByteCount
            + TensorPackFormat.TensorRecordHeaderByteCount
            + checked((ulong)rank * sizeof(ulong))
            + checked((ulong)nameByteCount)
            + payloadByteCount
        );
        return nextFileByteCount <= maximumFileByteCount
            ? nextFileByteCount
            : throw new TensorPackConfigurationException("TensorPack file exceeds the writer resource budget.");
    }
}
