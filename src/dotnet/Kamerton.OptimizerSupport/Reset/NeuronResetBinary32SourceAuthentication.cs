using System;
using System.Buffers.Binary;
using System.IO;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;
using FiniteSpanValidation = Kamerton.DataTypes.FiniteSpanValidation;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>Authenticates and decodes one ephemeral fp32 reset slice in bounded passes.</summary>
internal static class NeuronResetBinary32SourceAuthentication
{
    private const ulong Binary32ByteCount = sizeof(float);
    private const int TransferBufferByteCount = 64 * 1024;

    internal static float[] DecodeStable(IOptimizerBoundedByteSource source, ulong elementCount, string expectedSha256)
    {
        ArgumentNullException.ThrowIfNull(source);
        ulong expectedByteCount;
        try
        {
            expectedByteCount = checked(elementCount * Binary32ByteCount);
        }
        catch (OverflowException error)
        {
            throw new OptimizerException("Reset tensor byte count overflows uint64.", error);
        }

        RequireDeclaredExtent(source, expectedByteCount);
        byte[] expectedDigest = Convert.FromHexString(
            OptimizerStateArtifactCodec.RequireSha256(expectedSha256, "Reset tensor payload")
        );
        byte[] firstDigest = HashPass(source, expectedByteCount);
        if (!CryptographicOperations.FixedTimeEquals(expectedDigest, firstDigest))
        {
            throw new OptimizerException("Reset tensor payload SHA-256 mismatch.");
        }

        float[] decoded = OptimizerArrayAllocation.Allocate<float>(elementCount, "decoded reset slice");
        DecodePassResult secondPass;
        try
        {
            secondPass = DecodePass(source, expectedByteCount, elementCount, decoded);
        }
        catch
        {
            Array.Clear(decoded);
            throw;
        }

        if (!CryptographicOperations.FixedTimeEquals(firstDigest, secondPass.Digest))
        {
            Array.Clear(decoded);
            throw new OptimizerException("Reset tensor payload changed between bounded authentication passes.");
        }

        if (secondPass.ContainsNonFinite)
        {
            Array.Clear(decoded);
            DataTypeOperations.ValidateFinite(float.NaN, "Reset tensor payload value");
        }

        return decoded;
    }

    internal static string HashExact(IOptimizerBoundedByteSource source)
    {
        ArgumentNullException.ThrowIfNull(source);
        return Convert.ToHexStringLower(HashPass(source, source.ByteCount));
    }

    private static DecodePassResult DecodePass(
        IOptimizerBoundedByteSource source,
        ulong expectedByteCount,
        ulong elementCount,
        Span<float> destination
    )
    {
        RequireDeclaredExtent(source, expectedByteCount);
        using Stream stream = OpenReadable(source);
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = new byte[TransferBufferByteCount];
        int destinationIndex = 0;
        ulong remaining = expectedByteCount;
        bool containsNonFinite = false;
        while (remaining > 0)
        {
            int requested = checked((int)Math.Min(remaining, (ulong)buffer.Length));
            Span<byte> encodedChunk = buffer.AsSpan(0, requested);
            ReadExactChunk(stream, encodedChunk, hash);
            int chunkElementCount = checked(requested / sizeof(float));
            Span<float> decodedChunk = destination.Slice(destinationIndex, chunkElementCount);
            DecodeLittleEndian(encodedChunk, decodedChunk);
            containsNonFinite |= ContainsNonFinite(decodedChunk);
            destinationIndex = checked(destinationIndex + chunkElementCount);

            remaining -= checked((ulong)requested);
        }

        RequirePhysicalEnd(stream);
        if ((ulong)destinationIndex != elementCount)
        {
            throw new OptimizerException("Reset tensor element count mismatch.");
        }
        return new DecodePassResult(hash.GetHashAndReset(), containsNonFinite);
    }

    /// <summary>Whether any value is infinity or NaN, found by testing the binary32 exponent bits.</summary>
    internal static bool ContainsNonFinite(ReadOnlySpan<float> values)
    {
        return FiniteSpanValidation.ContainsNonFinite(values);
    }

    private static void DecodeLittleEndian(ReadOnlySpan<byte> source, Span<float> destination)
    {
        if (source.Length != checked(destination.Length * sizeof(float)))
        {
            throw new OptimizerException("Reset tensor chunk has a partial binary32 word.");
        }

        int sourceOffset = 0;
        for (int index = 0; index < destination.Length; index++)
        {
            int word = BinaryPrimitives.ReadInt32LittleEndian(source.Slice(sourceOffset, sizeof(float)));
            destination[index] = BitConverter.Int32BitsToSingle(word);
            sourceOffset += sizeof(float);
        }
    }

    private static byte[] HashPass(IOptimizerBoundedByteSource source, ulong expectedByteCount)
    {
        RequireDeclaredExtent(source, expectedByteCount);
        using Stream stream = OpenReadable(source);
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        byte[] buffer = new byte[TransferBufferByteCount];
        ulong remaining = expectedByteCount;
        while (remaining > 0)
        {
            int requested = checked((int)Math.Min(remaining, (ulong)buffer.Length));
            int read = stream.Read(buffer, 0, requested);
            if (read == 0)
            {
                throw new OptimizerException("Reset tensor payload ended before its declared extent.");
            }

            hash.AppendData(buffer, 0, read);
            remaining -= checked((ulong)read);
        }

        RequirePhysicalEnd(stream);
        return hash.GetHashAndReset();
    }

    private static Stream OpenReadable(IOptimizerBoundedByteSource source)
    {
        Stream stream = source.OpenSource();
        if (stream is null || !stream.CanRead)
        {
            stream?.Dispose();
            throw new OptimizerException("Reset tensor payload source must be readable.");
        }

        return stream;
    }

    private static void ReadExactChunk(Stream source, Span<byte> destination, IncrementalHash hash)
    {
        int offset = 0;
        while (offset < destination.Length)
        {
            int read = source.Read(destination[offset..]);
            if (read == 0)
            {
                throw new OptimizerException("Reset tensor payload ended before its declared extent.");
            }

            hash.AppendData(destination.Slice(offset, read));
            offset += read;
        }
    }

    private static void RequireDeclaredExtent(IOptimizerBoundedByteSource source, ulong expectedByteCount)
    {
        if (source.ByteCount != expectedByteCount)
        {
            throw new OptimizerException("Reset tensor payload byte count mismatch.");
        }
    }

    private static void RequirePhysicalEnd(Stream source)
    {
        if (source.ReadByte() != -1)
        {
            throw new OptimizerException("Reset tensor payload exceeds its declared extent.");
        }
    }

    private sealed record DecodePassResult(byte[] Digest, bool ContainsNonFinite);
}
