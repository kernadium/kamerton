using System;
using System.IO;
using System.Security.Cryptography;

namespace Kamerton.TensorPack.Reading;

internal static class TensorPackRecordSourceReader
{
    // implementation resource bound: payload source passes use fixed workspace for any u64 extent.
    private const int TransferBufferByteCount = 8 * 1024;

    internal static uint ComputeCrc(ITensorPackRecordSource source, ulong payloadByteCount)
    {
        ulong ignoredOutputByteCount = 0;
        return ReadExactPayload(source, payloadByteCount, null, null, ref ignoredOutputByteCount);
    }

    internal static void CopyVerified(
        ITensorPackRecordSource source,
        ulong payloadByteCount,
        uint expectedCrc32,
        Stream destination,
        IncrementalHash digest,
        ref ulong outputByteCount
    )
    {
        uint observedCrc32 = ReadExactPayload(source, payloadByteCount, destination, digest, ref outputByteCount);
        if (observedCrc32 != expectedCrc32)
        {
            throw new TensorPackConfigurationException(
                "TensorPack payload source changed between its CRC and emission passes."
            );
        }
    }

    private static uint ReadExactPayload(
        ITensorPackRecordSource recordSource,
        ulong payloadByteCount,
        Stream? destination,
        IncrementalHash? digest,
        ref ulong outputByteCount
    )
    {
        using Stream payloadSource = recordSource.OpenPayloadSource()
            ?? throw new TensorPackConfigurationException("TensorPack record source returned no payload stream.");
        if (!payloadSource.CanRead)
        {
            throw new TensorPackConfigurationException("TensorPack record payload source must be readable.");
        }

        Span<byte> transferBuffer = stackalloc byte[TransferBufferByteCount];
        ulong remainingByteCount = payloadByteCount;
        uint crcRemainder = Crc32IsoHdlc.InitialRemainder;
        while (remainingByteCount > 0)
        {
            int requestedByteCount = checked((int)Math.Min(remainingByteCount, checked((ulong)transferBuffer.Length)));
            int readByteCount = payloadSource.Read(transferBuffer[..requestedByteCount]);
            if (readByteCount == 0)
            {
                throw new TensorPackConfigurationException("TensorPack record payload source is truncated.");
            }

            ReadOnlySpan<byte> transferred = transferBuffer[..readByteCount];
            crcRemainder = Crc32IsoHdlc.Update(crcRemainder, transferred);
            if (destination is not null && digest is not null)
            {
                destination.Write(transferred);
                digest.AppendData(transferred);
                outputByteCount = checked(outputByteCount + checked((ulong)readByteCount));
            }

            remainingByteCount -= checked((ulong)readByteCount);
        }

        return payloadSource.ReadByte() == -1
            ? Crc32IsoHdlc.Complete(crcRemainder)
            : throw new TensorPackConfigurationException(
                "TensorPack record payload source exceeds its declared byte count."
            );
    }
}
