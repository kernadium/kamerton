using System;
using System.Collections.Generic;
using System.IO;
using System.Security.Cryptography;
using Kamerton.TensorPack.Reading;
using Kamerton.TensorPack.Writing;

namespace Kamerton.TensorPack;

internal static class TensorPackCodec
{
    // Implementation resource bound: array adapters accept payloads up to 16 MiB.
    internal const int TinyAdapterMaximumByteCount = 16 * 1024 * 1024;

    internal static string HashTensorPack(ReadOnlySpan<byte> tensorPackBytes)
    {
        EnsureTinyAdapterExtent(tensorPackBytes.Length);
        return Convert.ToHexStringLower(SHA256.HashData(tensorPackBytes));
    }

    internal static string HashTensorPack(
        Stream source,
        ulong expectedFileByteCount,
        TensorPackResourceBudget resourceBudget
    )
    {
        ValidateReadSource(source, expectedFileByteCount, resourceBudget);
        return TensorPackStreamHasher.Hash(source, expectedFileByteCount);
    }

    internal static TensorPackRecord[] ReadTensorPack(
        ReadOnlySpan<byte> tensorPackBytes,
        string expectedSha256,
        TensorPackResourceBudget resourceBudget
    )
    {
        ArgumentNullException.ThrowIfNull(resourceBudget);
        EnsureTinyAdapterExtent(tensorPackBytes.Length);
        byte[] expectedDigest = ParseSha256(expectedSha256);
        ValidateFileBudget(checked((ulong)tensorPackBytes.Length), resourceBudget);
        byte[] sourceBytes = tensorPackBytes.ToArray();
        AuthenticateTinyBytes(sourceBytes, expectedDigest);
        using MemoryStream source = new(sourceBytes, writable: false);
        return TensorPackReaderOperations.ReadAll(
            source,
            checked((ulong)sourceBytes.Length),
            expectedDigest,
            resourceBudget
        );
    }

    internal static void ReadTensorPack(
        Stream source,
        ulong authenticatedFileByteCount,
        string expectedSha256,
        TensorPackResourceBudget resourceBudget,
        ITensorPackStagedRecordSink stagedSink
    )
    {
        ArgumentNullException.ThrowIfNull(stagedSink);
        ValidateReadSource(source, authenticatedFileByteCount, resourceBudget);
        byte[] expectedDigest = ParseSha256(expectedSha256);
        try
        {
            TensorPackReaderOperations.ReadToStagedSink(
                source,
                authenticatedFileByteCount,
                expectedDigest,
                resourceBudget,
                stagedSink
            );
            stagedSink.Commit();
        }
        catch (Exception readError)
        {
            AbortAfterReadFailure(stagedSink, readError);
            throw;
        }
    }

    internal static TensorPackRecord ReadTensorPackRecord(
        ReadOnlySpan<byte> tensorPackBytes,
        string tensorName,
        string expectedSha256,
        TensorPackResourceBudget resourceBudget
    )
    {
        TensorPackName.Encode(tensorName);
        TensorPackRecord[] records = ReadTensorPack(tensorPackBytes, expectedSha256, resourceBudget);
        foreach (TensorPackRecord record in records)
        {
            if (string.Equals(record.Name, tensorName, StringComparison.Ordinal))
            {
                return record;
            }
        }

        throw new KeyNotFoundException($"TensorPack tensor name '{tensorName}' is absent.");
    }

    internal static TensorPackRecordDescriptor ReadTensorPackRecord(
        Stream source,
        ulong authenticatedFileByteCount,
        string tensorName,
        string expectedSha256,
        TensorPackResourceBudget resourceBudget,
        Span<byte> payloadDestination
    )
    {
        ValidateReadSource(source, authenticatedFileByteCount, resourceBudget);
        byte[] expectedDigest = ParseSha256(expectedSha256);
        byte[] tensorNameBytes = TensorPackName.Encode(tensorName);
        return TensorPackReaderOperations.ReadNamed(
            source,
            authenticatedFileByteCount,
            expectedDigest,
            resourceBudget,
            tensorName,
            tensorNameBytes,
            payloadDestination
        );
    }

    internal static void ValidateTensorPack(
        Stream source,
        ulong authenticatedFileByteCount,
        string expectedSha256,
        TensorPackResourceBudget resourceBudget
    )
    {
        ValidateReadSource(source, authenticatedFileByteCount, resourceBudget);
        TensorPackReaderOperations.Validate(
            source,
            authenticatedFileByteCount,
            ParseSha256(expectedSha256),
            resourceBudget
        );
    }

    internal static byte[] WriteTensorPack(IEnumerable<TensorPackRecord> records)
    {
        ArgumentNullException.ThrowIfNull(records);
        TensorPackResourceBudget tinyBudget = new(
            TinyAdapterMaximumByteCount,
            uint.MaxValue,
            TinyAdapterMaximumByteCount
        );
        using MemoryStream destination = new();
        TensorPackWriteResult result = TensorPackWriter.Write(destination, records, tinyBudget);
        destination.Position = 0;
        TensorPackReaderOperations.Validate(
            destination,
            result.ByteCount,
            Convert.FromHexString(result.Sha256),
            tinyBudget
        );
        return destination.ToArray();
    }

    internal static TensorPackWriteResult WriteTensorPack(
        ITensorPackStagedDestination destination,
        IEnumerable<ITensorPackRecordSource> records,
        TensorPackResourceBudget resourceBudget
    )
    {
        TensorPackWriteResult result = StageTensorPack(destination, records, resourceBudget);
        return TensorPackStagedWriter.Publish(destination, result);
    }

    internal static TensorPackWriteResult StageTensorPack(
        ITensorPackStagedDestination destination,
        IEnumerable<ITensorPackRecordSource> records,
        TensorPackResourceBudget resourceBudget
    )
    {
        ArgumentNullException.ThrowIfNull(destination);
        ArgumentNullException.ThrowIfNull(records);
        ArgumentNullException.ThrowIfNull(resourceBudget);
        return TensorPackStagedWriter.Stage(destination, records, resourceBudget);
    }

    private static void AbortAfterReadFailure(ITensorPackStagedRecordSink stagedSink, Exception readError)
    {
        try
        {
            stagedSink.Abort();
        }
        catch (Exception abortError)
        {
            throw new IOException(
                "TensorPack staged record abort failed after a read or commit failure.",
                new AggregateException(readError, abortError)
            );
        }
    }

    private static void ValidateReadSource(
        Stream source,
        ulong authenticatedFileByteCount,
        TensorPackResourceBudget resourceBudget
    )
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(resourceBudget);
        if (!source.CanRead)
        {
            throw new TensorPackConfigurationException("TensorPack source must be readable.");
        }

        ValidateFileBudget(authenticatedFileByteCount, resourceBudget);
    }

    private static void ValidateFileBudget(ulong authenticatedFileByteCount, TensorPackResourceBudget resourceBudget)
    {
        if (authenticatedFileByteCount > resourceBudget.MaximumFileByteCount)
        {
            throw new TensorPackFormatException("TensorPack exceeds the file resource budget.");
        }
    }

    private static byte[] ParseSha256(string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        bool valid = value.Length == 64;
        for (int characterIndex = 0; valid && characterIndex < value.Length; characterIndex++)
        {
            char character = value[characterIndex];
            valid = character is >= '0' and <= '9' or >= 'a' and <= 'f';
        }

        return valid
            ? Convert.FromHexString(value)
            : throw new TensorPackConfigurationException(
                "Expected TensorPack SHA-256 must be 64 lowercase hexadecimal characters."
            );
    }

    private static void AuthenticateTinyBytes(ReadOnlySpan<byte> tensorPackBytes, ReadOnlySpan<byte> expectedDigest)
    {
        byte[] observedDigest = SHA256.HashData(tensorPackBytes);
        if (!CryptographicOperations.FixedTimeEquals(expectedDigest, observedDigest))
        {
            throw new TensorPackFormatException("TensorPack complete-file SHA-256 does not match.");
        }
    }

    private static void EnsureTinyAdapterExtent(int byteCount)
    {
        if (byteCount > TinyAdapterMaximumByteCount)
        {
            throw new TensorPackConfigurationException(
                "TensorPack array adapter is limited to bounded in-memory artifacts; use streaming."
            );
        }
    }
}
