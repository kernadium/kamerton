using System;
using System.Collections.Generic;
using System.IO;
using Kamerton.Contracts.Semantics;
using Kamerton.TensorPack;
using Kamerton.TestSupport.Streams;
using Xunit;

namespace Kamerton.Educational.Tests.TensorPack;

/// <summary>Verifies bounded streaming reads and staged create-once writes.</summary>
public sealed class WhenTensorPackStreamsCrossTheCodecBoundary
{
    /// <summary>Verifies only the named payload is retained from a fragmented nonseekable source.</summary>
    [Fact]
    public void ShouldRetainOnlyRequestedPayloadWhenNonseekableSourceContainsLargePeers()
    {
        // Given: A pack with large payloads surrounding one small requested tensor
        byte[] largePayload = new byte[64 * 1024];
        byte[] wire = TensorPackCodec.WriteTensorPack([
            Record("a", largePayload),
            Record("b", [5, 6, 7]),
            Record("c", largePayload),
        ]);
        using FragmentedReadStream source = new(wire, fragmentByteCount: 13);
        byte[] destination = [0xCC, 0xCC, 0xCC, 0xCC, 0xCC];

        // When: The named streaming read copies into a caller-owned bounded destination
        TensorPackRecordDescriptor descriptor = TensorPackCodec.ReadTensorPackRecord(
            source,
            checked((ulong)wire.Length),
            "b",
            TensorPackCodec.HashTensorPack(wire),
            Budget(wire, (ulong)(largePayload.Length * 2 + 3)),
            destination
        );

        // Then: Only the requested extent changes while the complete source authenticates
        Assert.Equal("b", descriptor.Name);
        Assert.Equal(ElementDType.Unsigned8, descriptor.DType);
        Assert.Equal([3UL], descriptor.Dimensions.ToArray());
        Assert.Equal(3UL, descriptor.ElementCount);
        Assert.Equal(3UL, descriptor.PayloadByteCount);
        Assert.Equal([5, 6, 7, 0xCC, 0xCC], destination);
        Assert.Equal(wire.Length, source.TotalReadByteCount);
        Assert.InRange(source.MaximumRequestedByteCount, 1, 8 * 1024);
    }

    /// <summary>Verifies complete Stream validation consumes the source with fixed workspace.</summary>
    [Fact]
    public void ShouldConsumeCompletePackWhenStreamValidationIsRequested()
    {
        // Given: A nonseekable pack whose records are larger than the reader workspace
        byte[] payload = new byte[64 * 1024];
        byte[] wire = TensorPackCodec.WriteTensorPack([Record("a", payload), Record("b", payload)]);
        using FragmentedReadStream source = new(wire, fragmentByteCount: 19);

        // When: The complete streaming facade validates without requesting a payload
        TensorPackCodec.ValidateTensorPack(
            source,
            checked((ulong)wire.Length),
            TensorPackCodec.HashTensorPack(wire),
            Budget(wire, checked((ulong)payload.Length * 2))
        );

        // Then: Every byte is authenticated through bounded source reads
        Assert.Equal(wire.Length, source.TotalReadByteCount);
        Assert.InRange(source.MaximumRequestedByteCount, 1, 8 * 1024);
    }

    /// <summary>Verifies corruption after the named record invalidates and clears retained bytes.</summary>
    [Fact]
    public void ShouldClearRequestedPayloadWhenUnrequestedTrailingPayloadIsCorrupt()
    {
        // Given: A requested first record followed by an authenticated CRC-corrupt record
        byte[] corrupted = TensorPackCodec.WriteTensorPack([Record("a", [7, 8]), Record("b", [9])]);
        corrupted[^1] ^= 1;
        using FragmentedReadStream source = new(corrupted, fragmentByteCount: 5);
        byte[] destination = [0xAA, 0xAA, 0xAA, 0xAA];

        // When: The streaming read traverses the corrupt unrequested payload
        void Read()
        {
            _ = TensorPackCodec.ReadTensorPackRecord(
                source,
                checked((ulong)corrupted.Length),
                "a",
                TensorPackCodec.HashTensorPack(corrupted),
                Budget(corrupted, 3),
                destination
            );
        }

        // Then: CRC failure clears copied bytes and never returns unauthenticated content
        TensorPackFormatException error = Assert.Throws<TensorPackFormatException>(Read);
        Assert.Contains("CRC", error.Message, StringComparison.Ordinal);
        Assert.Equal([0, 0, 0xAA, 0xAA], destination);
        Assert.Equal(corrupted.Length, source.TotalReadByteCount);
    }

    /// <summary>Verifies complete-file SHA failure occurs after every declared byte is streamed.</summary>
    [Fact]
    public void ShouldClearRequestedPayloadWhenCompleteStreamingShaDoesNotMatch()
    {
        // Given: A valid two-record pack paired with a wrong complete-file digest
        const string WrongSha256 = "0000000000000000000000000000000000000000000000000000000000000000";
        byte[] wire = TensorPackCodec.WriteTensorPack([Record("a", [1, 2]), Record("b", [3, 4, 5])]);
        using FragmentedReadStream source = new(wire, fragmentByteCount: 3);
        byte[] destination = [0xAA, 0xAA];

        // When: The requested payload is tentatively copied while the whole pack hashes
        void Read()
        {
            _ = TensorPackCodec.ReadTensorPackRecord(
                source,
                checked((ulong)wire.Length),
                "a",
                WrongSha256,
                Budget(wire, 5),
                destination
            );
        }

        // Then: The reader consumes every byte, rejects SHA, and clears tentative content
        TensorPackFormatException error = Assert.Throws<TensorPackFormatException>(Read);
        Assert.Contains("SHA-256", error.Message, StringComparison.Ordinal);
        Assert.Equal([0, 0], destination);
        Assert.Equal(wire.Length, source.TotalReadByteCount);
    }

    /// <summary>Verifies destination capacity is checked before requested payload transfer.</summary>
    [Fact]
    public void ShouldRefuseBeforePayloadTransferWhenCallerDestinationIsTooSmall()
    {
        // Given: A requested payload larger than its caller-owned destination
        byte[] wire = TensorPackCodec.WriteTensorPack([Record("a", [1, 2, 3])]);
        using FragmentedReadStream source = new(wire, fragmentByteCount: 11);
        byte[] destination = [0xAA, 0xAA];

        // When: The streaming reader reaches the requested payload extent
        void Read()
        {
            _ = TensorPackCodec.ReadTensorPackRecord(
                source,
                checked((ulong)wire.Length),
                "a",
                TensorPackCodec.HashTensorPack(wire),
                Budget(wire, 3),
                destination
            );
        }

        // Then: Capacity refusal occurs before any payload byte reaches the destination
        TensorPackConfigurationException error = Assert.Throws<TensorPackConfigurationException>(Read);
        Assert.Contains("too small", error.Message, StringComparison.Ordinal);
        Assert.Equal([0xAA, 0xAA], destination);
        Assert.True(source.TotalReadByteCount < wire.Length);
    }

    /// <summary>Verifies staged bytes are reopened, validated, and create-once published.</summary>
    [Fact]
    public void ShouldPublishCanonicalBytesWhenCallerOwnsStagedDestination()
    {
        // Given: A caller-owned staged destination and one canonical record
        TensorPackRecord record = Record("a", [0, 1, 255]);
        using InMemoryTensorPackStagedDestination destination = new(corruptReopenedBytes: false);
        TensorPackResourceBudget budget = new(1UL << 20, 4, 1UL << 18);

        // When: The streaming writer completes its staged publication transaction
        TensorPackWriteResult result = TensorPackCodec.WriteTensorPack(destination, [record], budget);

        // Then: Reopened bytes validated before one create-once publication
        Assert.True(destination.Published);
        Assert.False(destination.Aborted);
        Assert.Equal(1, destination.ReopenCount);
        Assert.Equal(result.ByteCount, checked((ulong)destination.PublishedBytes.Length));
        Assert.Equal(result.Sha256, TensorPackCodec.HashTensorPack(destination.PublishedBytes));
        Assert.Equal(
            record,
            Assert.Single(TensorPackCodec.ReadTensorPack(destination.PublishedBytes, result.Sha256, budget))
        );
    }

    /// <summary>Verifies payload sources are independently reopened and streamed in bounded chunks.</summary>
    [Fact]
    public void ShouldUseTwoBoundedPassesWhenRecordPayloadSourceIsReopenable()
    {
        // Given: A stable reopenable payload larger than the writer workspace
        byte[] payload = new byte[64 * 1024];
        ReopenableTensorPackRecordSource source = new("a", payload);
        using InMemoryTensorPackStagedDestination destination = new(corruptReopenedBytes: false);
        TensorPackResourceBudget budget = new(1UL << 20, 1, (ulong)payload.Length);

        // When: The primary writer emits to caller-owned private staging
        TensorPackWriteResult result = TensorPackCodec.WriteTensorPack(destination, [source], budget);

        // Then: CRC and emission use separate bounded passes before publication
        Assert.Equal(2, source.OpenCount);
        Assert.InRange(source.MaximumRequestedByteCount, 1, 8 * 1024);
        Assert.True(destination.Published);
        Assert.Equal(result.ByteCount, checked((ulong)destination.PublishedBytes.Length));
    }

    /// <summary>Verifies a corrupt reopened stage aborts without publication.</summary>
    [Fact]
    public void ShouldAbortWithoutPublicationWhenReopenedStageIsCorrupt()
    {
        // Given: A caller-owned stage that corrupts bytes only on verification reopen
        using InMemoryTensorPackStagedDestination destination = new(corruptReopenedBytes: true);
        TensorPackResourceBudget budget = new(1UL << 20, 4, 1UL << 18);

        // When: The writer reopens and validates the corrupt private stage
        void Write()
        {
            _ = TensorPackCodec.WriteTensorPack(destination, [Record("a", [1, 2, 3])], budget);
        }

        // Then: Verification fails, staging aborts, and no bytes publish
        Assert.Throws<TensorPackFormatException>(Write);
        Assert.False(destination.Published);
        Assert.True(destination.Aborted);
        Assert.Empty(destination.PublishedBytes);
    }

    private static TensorPackResourceBudget Budget(byte[] wire, ulong payloadByteCount)
    {
        return new TensorPackResourceBudget(checked((ulong)wire.Length), 8, payloadByteCount);
    }

    private static TensorPackRecord Record(string name, byte[] payload)
    {
        return new TensorPackRecord(name, ElementDType.Unsigned8, [checked((ulong)payload.Length)], payload);
    }
}

/// <summary>Provides stable metadata and a fresh fragmented payload stream for each pass.</summary>
internal sealed class ReopenableTensorPackRecordSource : ITensorPackRecordSource
{
    private readonly ulong[] dimensions;
    private readonly List<FragmentedReadStream> openedSources = [];
    private readonly byte[] payload;

    internal ReopenableTensorPackRecordSource(string name, byte[] payload)
    {
        Name = name;
        this.payload = (byte[])payload.Clone();
        dimensions = [checked((ulong)payload.Length)];
    }

    public ElementDType DType => ElementDType.Unsigned8;

    public ReadOnlyMemory<ulong> Dimensions => dimensions;

    internal int MaximumRequestedByteCount
    {
        get
        {
            int maximumRequestedByteCount = 0;
            foreach (FragmentedReadStream source in openedSources)
            {
                maximumRequestedByteCount = Math.Max(maximumRequestedByteCount, source.MaximumRequestedByteCount);
            }

            return maximumRequestedByteCount;
        }
    }

    public string Name { get; }

    internal int OpenCount => openedSources.Count;

    public ulong PayloadByteCount => checked((ulong)payload.Length);

    public Stream OpenPayloadSource()
    {
        FragmentedReadStream source = new(payload, fragmentByteCount: 17);
        openedSources.Add(source);
        return source;
    }
}

/// <summary>Provides an in-memory private stage with independent verification reopening.</summary>
internal sealed class InMemoryTensorPackStagedDestination(bool corruptReopenedBytes)
    : ITensorPackStagedDestination,
        IDisposable
{
    private MemoryStream? stagingDestination;

    internal bool Aborted { get; private set; }

    internal long AbortedStageByteCount { get; private set; }

    internal byte[] PublishedBytes { get; private set; } = [];

    internal bool Published { get; private set; }

    internal int ReopenCount { get; private set; }

    internal int StagingOpenCount { get; private set; }

    internal byte[] StagedBytes => stagingDestination?.ToArray() ?? [];

    public void AbortStaging()
    {
        Aborted = true;
        AbortedStageByteCount = stagingDestination?.ToArray().LongLength ?? 0;
        stagingDestination?.Dispose();
        stagingDestination = null;
    }

    public void Dispose()
    {
        stagingDestination?.Dispose();
        stagingDestination = null;
        GC.SuppressFinalize(this);
    }

    public Stream OpenStagedSource()
    {
        ReopenCount++;
        byte[] reopenedBytes = stagingDestination?.ToArray()
            ?? throw new InvalidOperationException("TensorPack stage is absent.");
        if (corruptReopenedBytes)
        {
            reopenedBytes[^1] ^= 1;
        }

        return new FragmentedReadStream(reopenedBytes, fragmentByteCount: 7);
    }

    public Stream OpenStagingDestination()
    {
        StagingOpenCount++;
        stagingDestination = new MemoryStream();
        return stagingDestination;
    }

    public void PublishCreateOnce(TensorPackWriteResult result)
    {
        if (Published || ReopenCount != 1 || stagingDestination is null)
        {
            throw new InvalidOperationException("TensorPack stage was not independently reopened exactly once.");
        }

        byte[] stagedBytes = stagingDestination.ToArray();
        if (
            checked((ulong)stagedBytes.Length) != result.ByteCount
            || !string.Equals(TensorPackCodec.HashTensorPack(stagedBytes), result.Sha256, StringComparison.Ordinal)
        )
        {
            throw new InvalidOperationException("TensorPack staged identity does not match its publication receipt.");
        }

        PublishedBytes = stagedBytes;
        Published = true;
    }
}
