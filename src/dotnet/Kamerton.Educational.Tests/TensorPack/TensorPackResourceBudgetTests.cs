using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.TensorPack;
using Kamerton.TestSupport.Streams;
using Xunit;

namespace Kamerton.Educational.Tests.TensorPack;

/// <summary>Verifies caller-owned TensorPack resource limits.</summary>
public sealed class WhenTensorPackResourceBudgetIsApplied
{
    private static readonly byte[] KnownWire = Convert.FromHexString(
        "6b616d6572746f6e5f74706b0000000001000000010000004000000000000000"
            + "010005010000000003000000000000000300000000000000de0758cb00000000"
            + "0300000000000000610000000000000000000000000000000000000000000000"
            + "0000000000000000000000000000000000000000000000000000000000000000"
            + "0001ff"
    );

    /// <summary>Verifies each independent budget is enforced before excess retention.</summary>
    [Theory]
    [InlineData(130UL, 64U, 262144UL, Label = "file-bytes")]
    [InlineData(1048576UL, 0U, 262144UL, Label = "tensor-count")]
    [InlineData(1048576UL, 64U, 2UL, Label = "payload-bytes")]
    public void ShouldRefuseBeforePayloadCopyWhenResourceBudgetIsExceeded(
        ulong maximumFileByteCount,
        uint maximumTensorCount,
        ulong maximumTotalPayloadByteCount
    )
    {
        // Given: A caller budget exceeded by one independent pack resource
        TensorPackResourceBudget budget = new(maximumFileByteCount, maximumTensorCount, maximumTotalPayloadByteCount);

        // When: The known pack is decoded under that budget
        void Decode()
        {
            _ = TensorPackCodec.ReadTensorPack(KnownWire, TensorPackCodec.HashTensorPack(KnownWire), budget);
        }

        // Then: Decoding refuses the resource excess before payload retention
        TensorPackFormatException error = Assert.Throws<TensorPackFormatException>(Decode);
        Assert.Contains("resource budget", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies exact limits admit a pack without hidden global maxima.</summary>
    [Fact]
    public void ShouldAdmitPackWhenEveryResourceLimitIsExact()
    {
        // Given: A caller budget exactly matching every known-pack resource
        TensorPackResourceBudget budget = new((ulong)KnownWire.Length, 1, 3);

        // When: The known pack is decoded at the exact limits
        TensorPackRecord[] decoded = TensorPackCodec.ReadTensorPack(
            KnownWire,
            TensorPackCodec.HashTensorPack(KnownWire),
            budget
        );

        // Then: The single record is admitted without hidden limits
        Assert.Single(decoded);
    }

    /// <summary>Verifies external file bounds reject a stream before any source byte is read.</summary>
    [Fact]
    public void ShouldRefuseBeforeSourceReadWhenStreamingFileBudgetIsExceeded()
    {
        // Given: An authenticated extent one byte larger than the caller's file budget
        using FragmentedReadStream source = new(KnownWire, fragmentByteCount: 7);
        byte[] destination = [0xAA, 0xAA, 0xAA];
        TensorPackResourceBudget budget = new((ulong)KnownWire.Length - 1, 1, 3);

        // When: The named streaming read checks its caller-owned resource budget
        void Read()
        {
            _ = TensorPackCodec.ReadTensorPackRecord(
                source,
                checked((ulong)KnownWire.Length),
                "a",
                TensorPackCodec.HashTensorPack(KnownWire),
                budget,
                destination
            );
        }

        // Then: Refusal precedes both source I/O and destination mutation
        TensorPackFormatException error = Assert.Throws<TensorPackFormatException>(Read);
        Assert.Contains("resource budget", error.Message, StringComparison.Ordinal);
        Assert.Equal(0, source.TotalReadByteCount);
        Assert.Equal([0xAA, 0xAA, 0xAA], destination);
    }

    /// <summary>Verifies writer file preflight bounds metadata retained from a long source sequence.</summary>
    [Fact]
    public void ShouldStopEnumeratingRecordsWhenWriterFileBudgetIsExceeded()
    {
        // Given: A long lazy sequence paired with a file budget admitting only a few record minima
        List<ReopenableTensorPackRecordSource> enumeratedSources = [];
        using InMemoryTensorPackStagedDestination destination = new(corruptReopenedBytes: false);
        TensorPackResourceBudget budget = new(130, uint.MaxValue, ulong.MaxValue);
        IEnumerable<ITensorPackRecordSource> Sources()
        {
            for (int recordIndex = 0; recordIndex < 1_000_000; recordIndex++)
            {
                ReopenableTensorPackRecordSource source = new($"a.{recordIndex}", [0]);
                enumeratedSources.Add(source);
                yield return source;
            }
        }

        // When: The staged writer incrementally checks its minimum canonical wire extent
        void Write()
        {
            _ = TensorPackCodec.WriteTensorPack(destination, Sources(), budget);
        }

        // Then: File refusal bounds enumeration and precedes payload reads or private staging
        TensorPackConfigurationException error = Assert.Throws<TensorPackConfigurationException>(Write);
        Assert.Contains("resource budget", error.Message, StringComparison.Ordinal);
        Assert.Equal(3, enumeratedSources.Count);
        Assert.All(enumeratedSources, source => Assert.Equal(0, source.OpenCount));
        Assert.Equal(0, destination.StagingOpenCount);
        Assert.Equal(0L, destination.AbortedStageByteCount);
        Assert.False(destination.Aborted);
        Assert.False(destination.Published);
    }

    /// <summary>Verifies the fixed header budget is checked before private staging opens.</summary>
    [Fact]
    public void ShouldRefuseBeforeStagingWhenWriterHeaderExceedsFileBudget()
    {
        // Given: A budget one byte smaller than the canonical empty-pack header
        using InMemoryTensorPackStagedDestination destination = new(corruptReopenedBytes: false);
        TensorPackResourceBudget budget = new(31, 0, 0);

        // When: The non-publishing writer preflights an empty pack
        void Stage()
        {
            _ = TensorPackCodec.StageTensorPack(destination, [], budget);
        }

        // Then: Resource refusal precedes staging, verification, publication, and abort
        TensorPackConfigurationException error = Assert.Throws<TensorPackConfigurationException>(Stage);
        Assert.Contains("resource budget", error.Message, StringComparison.Ordinal);
        Assert.Equal(0, destination.StagingOpenCount);
        Assert.Equal(0, destination.ReopenCount);
        Assert.False(destination.Aborted);
        Assert.False(destination.Published);
    }

    /// <summary>Verifies the canonical name byte bound precedes UTF-8 allocation.</summary>
    [Fact]
    public void ShouldRefuseBeforeEncodingWhenCanonicalNameExceedsByteBound()
    {
        // Given: An otherwise canonical ASCII name one byte beyond the v1 name limit
        string oversizedName = new('a', 513);

        // When: The name crosses the resident-record name boundary
        void Construct()
        {
            _ = new TensorPackRecord(oversizedName, ElementDType.Unsigned8, [1], [0]);
        }

        // Then: The fixed name bound rejects it before any proportional UTF-8 byte allocation
        TensorPackConfigurationException error = Assert.Throws<TensorPackConfigurationException>(Construct);
        Assert.Contains("canonical grammar", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies the bounded array adapter stops at its explicit small-artifact cap.</summary>
    [Fact]
    public void ShouldRefuseOversizedArtifactWhenSmallArrayAdapterIsUsed()
    {
        // Given: A resident artifact one byte larger than the bounded array adapter cap
        byte[] oversizedArtifact = new byte[TensorPackCodec.TinyAdapterMaximumByteCount + 1];

        // When: The caller asks the small adapter to hash the resident bytes
        void Hash()
        {
            _ = TensorPackCodec.HashTensorPack(oversizedArtifact);
        }

        // Then: The adapter refuses before hashing or copying the artifact
        TensorPackConfigurationException error = Assert.Throws<TensorPackConfigurationException>(Hash);
        Assert.Contains("bounded in-memory", error.Message, StringComparison.Ordinal);
    }
}
