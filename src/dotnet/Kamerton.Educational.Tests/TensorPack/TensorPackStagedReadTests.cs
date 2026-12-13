using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Kamerton.Contracts.Semantics;
using Kamerton.TensorPack;
using Kamerton.TestSupport.Streams;
using Xunit;

namespace Kamerton.Educational.Tests.TensorPack;

/// <summary>Verifies all-record TensorPack reads remain private until complete authentication.</summary>
public sealed class WhenTensorPackRecordsStreamIntoPrivateStaging
{
    /// <summary>Verifies every record commits after one complete bounded streaming pass.</summary>
    [Fact]
    public void ShouldCommitEveryRecordWhenCompleteStreamAuthenticates()
    {
        // Given: A nonseekable pack containing one payload larger than the reader workspace
        byte[] largePayload = new byte[64 * 1024];
        largePayload[^1] = 0xA5;
        byte[] wire = TensorPackCodec.WriteTensorPack([Record("a", [1, 2]), Record("b", largePayload)]);
        using FragmentedReadStream source = new(wire, fragmentByteCount: 23);
        using InMemoryTensorPackStagedRecordSink stagedSink = new();

        // When: The all-record facade reads into caller-owned private record destinations
        TensorPackCodec.ReadTensorPack(
            source,
            checked((ulong)wire.Length),
            TensorPackCodec.HashTensorPack(wire),
            Budget(wire, checked((ulong)largePayload.Length + 2)),
            stagedSink
        );

        // Then: Complete authentication commits both exact records through bounded transfers
        Assert.True(stagedSink.Committed);
        Assert.False(stagedSink.Aborted);
        Assert.Equal(2, stagedSink.OpenCount);
        Assert.Equal(wire.Length, source.TotalReadByteCount);
        Assert.InRange(source.MaximumRequestedByteCount, 1, 8 * 1024);
        Assert.InRange(stagedSink.MaximumRequestedByteCount, 1, 8 * 1024);
        Assert.Equal("a", stagedSink.PublishedRecords[0].Descriptor.Name);
        Assert.Equal([1, 2], stagedSink.PublishedRecords[0].Payload);
        Assert.Equal("b", stagedSink.PublishedRecords[1].Descriptor.Name);
        Assert.Equal(
            [checked((ulong)largePayload.Length)],
            stagedSink.PublishedRecords[1].Descriptor.Dimensions.ToArray()
        );
        Assert.Equal(largePayload, stagedSink.PublishedRecords[1].Payload);
    }

    /// <summary>Verifies a final SHA failure aborts every privately staged record.</summary>
    [Fact]
    public void ShouldAbortEveryRecordWhenCompleteStreamingShaDoesNotMatch()
    {
        // Given: A valid pack paired with an incorrect complete-file digest
        const string WrongSha256 = "0000000000000000000000000000000000000000000000000000000000000000";
        byte[] wire = TensorPackCodec.WriteTensorPack([Record("a", [1, 2]), Record("b", [3, 4, 5])]);
        using FragmentedReadStream source = new(wire, fragmentByteCount: 7);
        using InMemoryTensorPackStagedRecordSink stagedSink = new();

        // When: Both records stage before the final digest check fails
        void Read()
        {
            TensorPackCodec.ReadTensorPack(
                source,
                checked((ulong)wire.Length),
                WrongSha256,
                Budget(wire, 5),
                stagedSink
            );
        }

        // Then: The complete source is consumed and no staged record becomes visible
        TensorPackFormatException error = Assert.Throws<TensorPackFormatException>(Read);
        Assert.Contains("SHA-256", error.Message, StringComparison.Ordinal);
        Assert.Equal(2, stagedSink.OpenCount);
        Assert.Equal(wire.Length, source.TotalReadByteCount);
        Assert.True(stagedSink.Aborted);
        Assert.False(stagedSink.Committed);
        Assert.Empty(stagedSink.PublishedRecords);
    }

    /// <summary>Verifies a trailing record CRC failure aborts the complete staged set.</summary>
    [Fact]
    public void ShouldAbortEveryRecordWhenTrailingPayloadCrcDoesNotMatch()
    {
        // Given: A re-authenticated pack whose final payload no longer matches its CRC
        byte[] corrupted = TensorPackCodec.WriteTensorPack([Record("a", [1, 2]), Record("b", [3, 4, 5])]);
        corrupted[^1] ^= 1;
        using FragmentedReadStream source = new(corrupted, fragmentByteCount: 11);
        using InMemoryTensorPackStagedRecordSink stagedSink = new();

        // When: The final payload fails after the preceding record was privately staged
        void Read()
        {
            TensorPackCodec.ReadTensorPack(
                source,
                checked((ulong)corrupted.Length),
                TensorPackCodec.HashTensorPack(corrupted),
                Budget(corrupted, 5),
                stagedSink
            );
        }

        // Then: CRC validation aborts the whole set without publication
        TensorPackFormatException error = Assert.Throws<TensorPackFormatException>(Read);
        Assert.Contains("CRC", error.Message, StringComparison.Ordinal);
        Assert.Equal(corrupted.Length, source.TotalReadByteCount);
        Assert.True(stagedSink.Aborted);
        Assert.False(stagedSink.Committed);
        Assert.Empty(stagedSink.PublishedRecords);
    }

    /// <summary>Verifies an extra physical byte aborts after every declared record stages.</summary>
    [Fact]
    public void ShouldAbortEveryRecordWhenSourceExceedsAuthenticatedExtent()
    {
        // Given: A valid authenticated extent followed by one undeclared physical byte
        byte[] wire = TensorPackCodec.WriteTensorPack([Record("a", [1, 2, 3])]);
        byte[] extended = [.. wire, 0];
        using FragmentedReadStream source = new(extended, fragmentByteCount: 13);
        using InMemoryTensorPackStagedRecordSink stagedSink = new();

        // When: Exact-EOF validation probes beyond the declared authenticated extent
        void Read()
        {
            TensorPackCodec.ReadTensorPack(
                source,
                checked((ulong)wire.Length),
                TensorPackCodec.HashTensorPack(wire),
                Budget(wire, 3),
                stagedSink
            );
        }

        // Then: The extra byte prevents commit and discards the staged record
        TensorPackFormatException error = Assert.Throws<TensorPackFormatException>(Read);
        Assert.Contains("exceeds", error.Message, StringComparison.Ordinal);
        Assert.Equal(extended.Length, source.TotalReadByteCount);
        Assert.True(stagedSink.Aborted);
        Assert.False(stagedSink.Committed);
        Assert.Empty(stagedSink.PublishedRecords);
    }

    /// <summary>Verifies file-budget refusal occurs before source I/O or sink transaction entry.</summary>
    [Fact]
    public void ShouldRefuseBeforeTransactionWhenStagedReadFileBudgetIsExceeded()
    {
        // Given: An authenticated extent one byte beyond the caller's file budget
        byte[] wire = TensorPackCodec.WriteTensorPack([Record("a", [1])]);
        using FragmentedReadStream source = new(wire, fragmentByteCount: 5);
        using InMemoryTensorPackStagedRecordSink stagedSink = new();
        TensorPackResourceBudget budget = new((ulong)wire.Length - 1, 1, 1);

        // When: The facade validates caller-owned bounds before starting the sink transaction
        void Read()
        {
            TensorPackCodec.ReadTensorPack(
                source,
                checked((ulong)wire.Length),
                TensorPackCodec.HashTensorPack(wire),
                budget,
                stagedSink
            );
        }

        // Then: Neither source nor sink is touched by the rejected configuration
        Assert.Throws<TensorPackFormatException>(Read);
        Assert.Equal(0, source.TotalReadByteCount);
        Assert.Equal(0, stagedSink.OpenCount);
        Assert.False(stagedSink.Aborted);
        Assert.False(stagedSink.Committed);
    }

    private static TensorPackResourceBudget Budget(byte[] wire, ulong payloadByteCount)
    {
        return new TensorPackResourceBudget((ulong)wire.Length, 8, payloadByteCount);
    }

    private static TensorPackRecord Record(string name, byte[] payload)
    {
        return new TensorPackRecord(name, ElementDType.Unsigned8, [checked((ulong)payload.Length)], payload);
    }
}

/// <summary>Verifies exact-length SHA-256 over large bounded TensorPack streams.</summary>
public sealed class WhenTensorPackStreamHashIsRequested
{
    private const string LargeZeroSha256 = "1003b1b5dc078189799a1216ce0f9fbcebb94e8b6b83c58c4b03345f07f94ced";

    /// <summary>Verifies hashing streams beyond the resident-adapter cap uses bounded workspace.</summary>
    [Fact]
    public void ShouldHashDeclaredLargeStreamWhenArtifactExceedsResidentAdapterCap()
    {
        // Given: An independently hashed all-zero stream one byte beyond the resident cap
        int zeroByteCount = TensorPackCodec.TinyAdapterMaximumByteCount + 1;
        ulong byteCount = checked((ulong)zeroByteCount);
        using FragmentedReadStream source = new(new byte[zeroByteCount], fragmentByteCount: 29);
        TensorPackResourceBudget budget = new(byteCount, 0, 0);

        // When: The standalone streaming operation hashes the exact declared extent
        string observedSha256 = TensorPackCodec.HashTensorPack(source, byteCount, budget);

        // Then: The lowercase digest is exact and source requests stay bounded
        Assert.Equal(LargeZeroSha256, observedSha256);
        Assert.Equal(zeroByteCount, source.TotalReadByteCount);
        Assert.InRange(source.MaximumRequestedByteCount, 1, 8 * 1024);
    }

    /// <summary>Verifies streaming hash rejects either truncation or undeclared physical bytes.</summary>
    [Theory]
    [InlineData(9UL, "shorter", Label = "truncated")]
    [InlineData(7UL, "exceeds", Label = "extra-byte")]
    [InlineData(ulong.MaxValue, "shorter", Label = "u64-maximum")]
    public void ShouldRefuseLengthMismatchWhenStreamingHashExtentDiffers(
        ulong expectedFileByteCount,
        string expectedMessage
    )
    {
        // Given: An eight-byte source paired with a different declared extent
        using FragmentedReadStream source = new([.. Enumerable.Repeat((byte)0x5A, 8)], fragmentByteCount: 3);
        TensorPackResourceBudget budget = new(expectedFileByteCount, 0, 0);

        // When: The exact-length streaming hasher reaches truncation or its EOF probe
        void Hash()
        {
            _ = TensorPackCodec.HashTensorPack(source, expectedFileByteCount, budget);
        }

        // Then: The mismatched extent is rejected after consuming all available boundary bytes
        TensorPackFormatException error = Assert.Throws<TensorPackFormatException>(Hash);
        Assert.Contains(expectedMessage, error.Message, StringComparison.Ordinal);
        Assert.Equal(8, source.TotalReadByteCount);
    }

    /// <summary>Verifies hash file-budget refusal occurs before reading the source.</summary>
    [Fact]
    public void ShouldRefuseBeforeSourceReadWhenStreamingHashBudgetIsExceeded()
    {
        // Given: A declared hash extent one byte beyond the caller's file budget
        using FragmentedReadStream source = new(new byte[9], fragmentByteCount: 3);
        TensorPackResourceBudget budget = new(8, 0, 0);

        // When: The standalone hasher validates the declared resource extent
        void Hash()
        {
            _ = TensorPackCodec.HashTensorPack(source, 9, budget);
        }

        // Then: Resource refusal precedes every source read
        TensorPackFormatException error = Assert.Throws<TensorPackFormatException>(Hash);
        Assert.Contains("resource budget", error.Message, StringComparison.Ordinal);
        Assert.Equal(0, source.TotalReadByteCount);
    }
}

/// <summary>Stores all streamed records privately until a single authenticated commit.</summary>
internal sealed class InMemoryTensorPackStagedRecordSink : ITensorPackStagedRecordSink, IDisposable
{
    private readonly List<TensorPackPendingRecord> pendingRecords = [];
    private TensorPackPublishedRecord[] publishedRecords = [];

    internal bool Aborted { get; private set; }

    internal bool Committed { get; private set; }

    internal int MaximumRequestedByteCount
    {
        get
        {
            int maximumRequestedByteCount = 0;
            foreach (TensorPackPendingRecord record in pendingRecords)
            {
                maximumRequestedByteCount = Math.Max(
                    maximumRequestedByteCount,
                    record.Payload.MaximumRequestedByteCount
                );
            }

            return maximumRequestedByteCount;
        }
    }

    internal int OpenCount { get; private set; }

    internal IReadOnlyList<TensorPackPublishedRecord> PublishedRecords => publishedRecords;

    public void Abort()
    {
        Aborted = true;
        publishedRecords = [];
        DisposePendingRecords();
        pendingRecords.Clear();
    }

    public void Commit()
    {
        if (Aborted || Committed)
        {
            throw new InvalidOperationException("TensorPack staged record sink is not committable.");
        }

        TensorPackPublishedRecord[] authenticatedRecords = new TensorPackPublishedRecord[pendingRecords.Count];
        for (int recordIndex = 0; recordIndex < pendingRecords.Count; recordIndex++)
        {
            TensorPackPendingRecord record = pendingRecords[recordIndex];
            authenticatedRecords[recordIndex] = new TensorPackPublishedRecord(
                record.Descriptor,
                record.Payload.ToArray()
            );
        }

        publishedRecords = authenticatedRecords;
        Committed = true;
    }

    public void Dispose()
    {
        DisposePendingRecords();
        GC.SuppressFinalize(this);
    }

    public Stream OpenRecord(TensorPackRecordDescriptor descriptor)
    {
        if (Aborted || Committed)
        {
            throw new InvalidOperationException("TensorPack staged record sink is closed.");
        }

        TensorPackTrackingMemoryStream payload = new();
        pendingRecords.Add(new TensorPackPendingRecord(descriptor, payload));
        OpenCount++;
        return payload;
    }

    private void DisposePendingRecords()
    {
        foreach (TensorPackPendingRecord record in pendingRecords)
        {
            record.Payload.Dispose();
        }
    }
}

/// <summary>Retains one private record before complete-file authentication.</summary>
internal sealed record TensorPackPendingRecord(
    TensorPackRecordDescriptor Descriptor,
    TensorPackTrackingMemoryStream Payload
);

/// <summary>Represents one record exposed only after authenticated commit.</summary>
internal sealed record TensorPackPublishedRecord(TensorPackRecordDescriptor Descriptor, byte[] Payload);

/// <summary>Tracks bounded writes while acting as caller-owned private payload storage.</summary>
internal sealed class TensorPackTrackingMemoryStream : MemoryStream
{
    internal int MaximumRequestedByteCount { get; private set; }

    public override void Write(byte[] buffer, int offset, int count)
    {
        MaximumRequestedByteCount = Math.Max(MaximumRequestedByteCount, count);
        base.Write(buffer, offset, count);
    }

    public override void Write(ReadOnlySpan<byte> buffer)
    {
        MaximumRequestedByteCount = Math.Max(MaximumRequestedByteCount, buffer.Length);
        base.Write(buffer);
    }
}
