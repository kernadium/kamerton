using System;
using System.IO;

namespace Kamerton.TensorPack.Reading;

internal static class TensorPackPayloadReader
{
    // implementation resource bound: this fixed workspace makes memory independent of payload extent.
    private const int TransferBufferByteCount = 8 * 1024;

    internal static void Read(
        TensorPackAuthenticatedStream input,
        ulong payloadByteCount,
        uint expectedCrc32,
        Span<byte> retainedPayload
    )
    {
        Transfer(input, payloadByteCount, expectedCrc32, retainedPayload, null);
    }

    internal static void Copy(
        TensorPackAuthenticatedStream input,
        ulong payloadByteCount,
        uint expectedCrc32,
        Stream payloadDestination
    )
    {
        Transfer(input, payloadByteCount, expectedCrc32, [], payloadDestination);
    }

    private static void Transfer(
        TensorPackAuthenticatedStream input,
        ulong payloadByteCount,
        uint expectedCrc32,
        Span<byte> retainedPayload,
        Stream? payloadDestination
    )
    {
        Span<byte> transferBuffer = stackalloc byte[TransferBufferByteCount];
        ulong remainingByteCount = payloadByteCount;
        int retainedOffset = 0;
        uint crcRemainder = Crc32IsoHdlc.InitialRemainder;
        try
        {
            while (remainingByteCount > 0)
            {
                int requestedByteCount = checked(
                    (int)Math.Min(remainingByteCount, checked((ulong)transferBuffer.Length))
                );
                Span<byte> transferred = transferBuffer[..requestedByteCount];
                input.ReadRequired(transferred, "tensor payload");
                crcRemainder = Crc32IsoHdlc.Update(crcRemainder, transferred);
                payloadDestination?.Write(transferred);
                if (!retainedPayload.IsEmpty)
                {
                    transferred.CopyTo(retainedPayload[retainedOffset..]);
                    retainedOffset = checked(retainedOffset + requestedByteCount);
                }

                remainingByteCount -= checked((ulong)requestedByteCount);
            }

            if (Crc32IsoHdlc.Complete(crcRemainder) != expectedCrc32)
            {
                throw new TensorPackFormatException("TensorPack payload CRC-32/ISO-HDLC does not match.");
            }
        }
        catch
        {
            retainedPayload[..retainedOffset].Clear();
            throw;
        }
    }
}
