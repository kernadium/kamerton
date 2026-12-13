using System;
using System.IO;
using System.Security.Cryptography;

namespace Kamerton.TensorPack;

internal static class TensorPackStreamHasher
{
    // implementation resource bound: hashing uses fixed workspace for every declared u64 extent.
    private const int TransferBufferByteCount = 8 * 1024;

    internal static string Hash(Stream source, ulong expectedFileByteCount)
    {
        using IncrementalHash digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        Span<byte> transferBuffer = stackalloc byte[TransferBufferByteCount];
        ulong remainingByteCount = expectedFileByteCount;
        while (remainingByteCount > 0)
        {
            int requestedByteCount = checked((int)Math.Min(remainingByteCount, checked((ulong)transferBuffer.Length)));
            int readByteCount = source.Read(transferBuffer[..requestedByteCount]);
            if (readByteCount == 0)
            {
                throw new TensorPackFormatException("TensorPack source is shorter than its expected file byte count.");
            }

            digest.AppendData(transferBuffer[..readByteCount]);
            remainingByteCount -= checked((ulong)readByteCount);
        }

        return source.ReadByte() == -1
            ? Convert.ToHexStringLower(digest.GetHashAndReset())
            : throw new TensorPackFormatException("TensorPack source exceeds its expected file byte count.");
    }
}
