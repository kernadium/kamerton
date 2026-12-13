using System;
using System.IO;
using System.Security.Cryptography;

namespace Kamerton.TensorPack;

/// <summary>Tracks checked TensorPack offsets while hashing every declared source byte.</summary>
internal sealed class TensorPackAuthenticatedStream : IDisposable
{
    // implementation resource bound: this fixed workspace makes memory independent of file extent.
    private const int TransferBufferByteCount = 8 * 1024;

    private readonly ulong authenticatedFileByteCount;
    private readonly IncrementalHash digest;
    private readonly Stream source;

    internal TensorPackAuthenticatedStream(Stream source, ulong authenticatedFileByteCount)
    {
        this.source = source;
        this.authenticatedFileByteCount = authenticatedFileByteCount;
        digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
    }

    internal ulong Offset { get; private set; }

    public void Dispose()
    {
        digest.Dispose();
    }

    internal void CompleteAuthentication(ReadOnlySpan<byte> expectedDigest)
    {
        bool hasDeclaredTrailingBytes = Offset < authenticatedFileByteCount;
        if (hasDeclaredTrailingBytes)
        {
            DrainDeclaredBytes(authenticatedFileByteCount - Offset);
        }

        if (source.ReadByte() != -1)
        {
            throw new TensorPackFormatException("TensorPack source exceeds its authenticated file byte count.");
        }

        byte[] observedDigest = digest.GetHashAndReset();
        if (!CryptographicOperations.FixedTimeEquals(expectedDigest, observedDigest))
        {
            throw new TensorPackFormatException("TensorPack complete-file SHA-256 does not match.");
        }

        if (hasDeclaredTrailingBytes)
        {
            throw new TensorPackFormatException("TensorPack contains trailing bytes after the declared tensors.");
        }
    }

    internal void EnsureRemaining(ulong byteCount, string role)
    {
        if (Offset > authenticatedFileByteCount || byteCount > authenticatedFileByteCount - Offset)
        {
            throw new TensorPackFormatException($"TensorPack has a truncated {role}.");
        }
    }

    internal void ReadRequired(Span<byte> destination, string role)
    {
        EnsureRemaining(checked((ulong)destination.Length), role);
        int filledByteCount = 0;
        while (filledByteCount < destination.Length)
        {
            int readByteCount = source.Read(destination[filledByteCount..]);
            if (readByteCount == 0)
            {
                throw new TensorPackFormatException($"TensorPack has a truncated {role}.");
            }

            ReadOnlySpan<byte> readBytes = destination.Slice(filledByteCount, readByteCount);
            digest.AppendData(readBytes);
            filledByteCount = checked(filledByteCount + readByteCount);
            Offset = checked(Offset + checked((ulong)readByteCount));
        }
    }

    private void DrainDeclaredBytes(ulong byteCount)
    {
        Span<byte> transferBuffer = stackalloc byte[TransferBufferByteCount];
        ulong remainingByteCount = byteCount;
        while (remainingByteCount > 0)
        {
            int requestedByteCount = checked((int)Math.Min(remainingByteCount, checked((ulong)transferBuffer.Length)));
            ReadRequired(transferBuffer[..requestedByteCount], "trailing bytes");
            remainingByteCount -= checked((ulong)requestedByteCount);
        }
    }
}
