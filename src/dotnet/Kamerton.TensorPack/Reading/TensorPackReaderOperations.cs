using System;
using System.Collections.Generic;
using System.IO;

namespace Kamerton.TensorPack.Reading;

internal static class TensorPackReaderOperations
{
    internal static TensorPackRecord[] ReadAll(
        Stream source,
        ulong authenticatedFileByteCount,
        ReadOnlySpan<byte> expectedDigest,
        TensorPackResourceBudget resourceBudget
    )
    {
        using TensorPackAuthenticatedStream input = new(source, authenticatedFileByteCount);
        TensorPackReader reader = new(input, resourceBudget, null, null);
        List<TensorPackRecord> retainedRecords = [];
        reader.ReadRecords(retainedRecords, [], null);
        input.CompleteAuthentication(expectedDigest);
        return [.. retainedRecords];
    }

    internal static TensorPackRecordDescriptor ReadNamed(
        Stream source,
        ulong authenticatedFileByteCount,
        ReadOnlySpan<byte> expectedDigest,
        TensorPackResourceBudget resourceBudget,
        string requestedName,
        byte[] requestedNameBytes,
        Span<byte> payloadDestination
    )
    {
        using TensorPackAuthenticatedStream input = new(source, authenticatedFileByteCount);
        TensorPackReader reader = new(input, resourceBudget, requestedName, requestedNameBytes);
        try
        {
            reader.ReadRecords(null, payloadDestination, null);
            input.CompleteAuthentication(expectedDigest);
            return reader.CreateRequestedDescriptor();
        }
        catch
        {
            payloadDestination[..reader.RequestedBytesWritten].Clear();
            throw;
        }
    }

    internal static void ReadToStagedSink(
        Stream source,
        ulong authenticatedFileByteCount,
        ReadOnlySpan<byte> expectedDigest,
        TensorPackResourceBudget resourceBudget,
        ITensorPackStagedRecordSink stagedSink
    )
    {
        using TensorPackAuthenticatedStream input = new(source, authenticatedFileByteCount);
        TensorPackReader reader = new(input, resourceBudget, null, null);
        reader.ReadRecords(null, [], stagedSink);
        input.CompleteAuthentication(expectedDigest);
    }

    internal static void Validate(
        Stream source,
        ulong authenticatedFileByteCount,
        ReadOnlySpan<byte> expectedDigest,
        TensorPackResourceBudget resourceBudget
    )
    {
        using TensorPackAuthenticatedStream input = new(source, authenticatedFileByteCount);
        TensorPackReader reader = new(input, resourceBudget, null, null);
        reader.ReadRecords(null, [], null);
        input.CompleteAuthentication(expectedDigest);
    }
}
