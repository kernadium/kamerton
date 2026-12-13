using System;
using System.IO;
using System.Security.Cryptography;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.InMemory;
using Kamerton.TestSupport.Streams;
using Xunit;
using static Kamerton.Educational.Tests.Artifact.Publication.ArtifactPublicationTestContext;

namespace Kamerton.Educational.Tests.Artifact;

/// <summary>Runs one portable staged-artifact-store contract over both implementations.</summary>
public sealed class ArtifactStoreContractTests
{
    /// <summary>Verifies exact staging, evidence, publication, and idempotent removal.</summary>
    /// <param name="storeKind">The implementation exercised by the shared contract.</param>
    [Theory]
    [InlineData("filesystem", Label = "filesystem")]
    [InlineData("memory", Label = "memory")]
    public void ShouldRoundTripExactBytesWhenStorePublishesAndDeletes(string storeKind)
    {
        // Given: Exact content, a shared store harness, and a fragmented source stream.
        byte[] content = new byte[(64 * 1024) + 17];
        Array.Fill(content, (byte)0x5A);
        using StoreHarness harness = StoreHarness.Create(storeKind);
        using FragmentedReadStream source = new(content, fragmentByteCount: 37);

        // When: The artifact is staged, preflighted, published, read, and deleted twice.
        StagedArtifact artifact = harness.Store.Stage(
            harness.Destination,
            source,
            checked((ulong)content.LongLength),
            "weights"
        );
        harness.Store.Preflight(artifact);
        harness.Store.Publish(artifact);
        byte[] observed = harness.ReadPublished();
        StagedArtifactDeleteResult firstDelete = harness.Store.Delete(artifact);
        StagedArtifactDeleteResult secondDelete = harness.Store.Delete(artifact);

        // Then: Digest, bytes, chunk bound, and idempotent deletion match the store contract.
        Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(content)), artifact.Sha256);
        Assert.Equal(content, observed);
        Assert.InRange(source.MaximumRequestedByteCount, 1, 64 * 1024);
        Assert.Equal(StagedArtifactDeleteResult.PublishedRemoved, firstDelete);
        Assert.Equal(StagedArtifactDeleteResult.AlreadyAbsent, secondDelete);
        Assert.False(harness.IsPublished());
    }

    /// <summary>Verifies create-once preflight without modifying the occupying artifact.</summary>
    /// <param name="storeKind">The implementation exercised by the shared contract.</param>
    [Theory]
    [InlineData("filesystem", Label = "filesystem")]
    [InlineData("memory", Label = "memory")]
    public void ShouldPreserveExistingBytesWhenDestinationIsOccupied(string storeKind)
    {
        // Given: A staged contender and a published incumbent at the same destination.
        using StoreHarness harness = StoreHarness.Create(storeKind);
        StagedArtifact contender = harness.Store.Stage(
            harness.Destination,
            new MemoryStream([1], writable: false),
            1,
            "contender"
        );
        StagedArtifact incumbent = harness.Store.Stage(
            harness.Destination,
            new MemoryStream([9], writable: false),
            1,
            "incumbent"
        );
        harness.Store.Publish(incumbent);

        // When: Preflight checks the contender against the occupied destination.
        void Act()
        {
            harness.Store.Preflight(contender);
        }

        // Then: Preflight rejects the contender without altering the incumbent bytes.
        ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(Act);
        Assert.Equal(ArtifactWriteException.OutputAlreadyExists, error.Code);
        Assert.Equal([9], harness.ReadPublished());
        Assert.Equal(StagedArtifactDeleteResult.StagedRemoved, harness.Store.Delete(contender));
        Assert.Equal(StagedArtifactDeleteResult.PublishedRemoved, harness.Store.Delete(incumbent));
    }

    /// <summary>Verifies both short and trailing sources are rejected before publication.</summary>
    /// <param name="storeKind">The implementation exercised by the shared contract.</param>
    /// <param name="sourceByteCount">The actual source extent.</param>
    /// <param name="declaredByteCount">The authenticated declared extent.</param>
    [Theory]
    [InlineData("filesystem", 1, 2, Label = "filesystem_short")]
    [InlineData("filesystem", 2, 1, Label = "filesystem_trailing")]
    [InlineData("memory", 1, 2, Label = "memory_short")]
    [InlineData("memory", 2, 1, Label = "memory_trailing")]
    public void ShouldPublishNothingWhenSourceExtentIsWrong(
        string storeKind,
        int sourceByteCount,
        int declaredByteCount
    )
    {
        // Given: A store and source whose actual extent differs from its declaration.
        using StoreHarness harness = StoreHarness.Create(storeKind);
        byte[] content = new byte[sourceByteCount];

        // When: The mismatched source is staged.
        void Act()
        {
            harness.Store.Stage(
                harness.Destination,
                new MemoryStream(content, writable: false),
                checked((ulong)declaredByteCount),
                "weights"
            );
        }

        // Then: Staging fails before publication and leaves no filesystem residue.
        Assert.Throws<IOException>(Act);
        Assert.False(harness.IsPublished());
        Assert.Empty(Directory.EnumerateFiles(harness.Directory));
    }

    /// <summary>Verifies the in-memory implementation refuses its explicit budget pre-read.</summary>
    [Fact]
    public void ShouldReadNothingWhenInMemoryRetentionBudgetIsExceeded()
    {
        // Given: An in-memory store budget smaller than the declared source extent.
        string directory = CreateTestDirectory();
        try
        {
            InMemoryStagedArtifactStore store = new(maximumRetainedByteCount: 1);
            using FragmentedReadStream source = new([1, 2], fragmentByteCount: 1);

            // When: The oversized source is staged.
            void Act()
            {
                store.Stage(Path.Combine(directory, "artifact.bin"), source, 2, "weights");
            }

            // Then: The store rejects before reading or retaining any bytes.
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(Act);
            Assert.Equal(ArtifactWriteException.OutputResourceLimitExceeded, error.Code);
            Assert.Equal(0, source.MaximumRequestedByteCount);
            Assert.Empty(Directory.EnumerateFiles(directory));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Owns implementation-specific observation while sharing all contract assertions.</summary>
    private sealed class StoreHarness : IDisposable
    {
        private StoreHarness(string directory, IStagedArtifactStore store, InMemoryStagedArtifactStore? memoryStore)
        {
            Directory = directory;
            Destination = Path.Combine(directory, "artifact.bin");
            Store = store;
            MemoryStore = memoryStore;
        }

        internal string Destination { get; }

        internal string Directory { get; }

        internal IStagedArtifactStore Store { get; }

        private InMemoryStagedArtifactStore? MemoryStore { get; }

        internal static StoreHarness Create(string storeKind)
        {
            string directory = CreateTestDirectory();
            return storeKind switch
            {
                "filesystem" => new StoreHarness(directory, new FileSystemStagedArtifactStore(), memoryStore: null),
                "memory" => CreateMemory(directory),
                _ => throw new ArgumentOutOfRangeException(nameof(storeKind)),
            };
        }

        internal bool IsPublished()
        {
            return MemoryStore is null ? File.Exists(Destination) : MemoryStore.ContainsPublished(Destination);
        }

        internal byte[] ReadPublished()
        {
            if (MemoryStore is null)
            {
                return File.ReadAllBytes(Destination);
            }

            using MemoryStream destination = new();
            MemoryStore.CopyPublishedTo(Destination, destination);
            return destination.ToArray();
        }

        public void Dispose()
        {
            System.IO.Directory.Delete(Directory, recursive: true);
        }

        private static StoreHarness CreateMemory(string directory)
        {
            InMemoryStagedArtifactStore store = new(4 * 1024 * 1024);
            return new StoreHarness(directory, store, store);
        }
    }
}
