using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.RunnerSupport;
using Kamerton.TestSupport.Streams;
using Xunit;
using static Kamerton.Educational.Tests.Artifact.Publication.ArtifactPublicationTestContext;

namespace Kamerton.Educational.Tests.Artifact.Publication;

/// <summary>Verifies successful staged whole-set publication and terminal behavior.</summary>
public sealed class ArtifactPublicationTransactionTests
{
    /// <summary>Verifies request-order publication with the report as final commit evidence.</summary>
    [Fact]
    public void ShouldPublishReportLastWhenTwoOutputSetIsComplete()
    {
        // Given: A transaction with two authenticated outputs staged in request order.
        string directory = CreateTestDirectory();
        try
        {
            ArtifactPublicationPlan plan = CreatePlan(directory, "first", "second");
            using ArtifactPublicationTransaction transaction = CreateFileSystemTransaction(plan);
            ArtifactReference first = transaction.StageOutput("first", new MemoryStream([1, 2, 3], writable: false), 3);
            ArtifactReference second = transaction.StageOutput("second", new MemoryStream([4, 5], writable: false), 2);

            // When: The complete output set is committed.
            transaction.Commit(CreateReport([first, second]));

            // Then: Both outputs and an ordered report publish with no temporary files.
            Assert.Equal([1, 2, 3], File.ReadAllBytes(Path.Combine(directory, "first.bin")));
            Assert.Equal([4, 5], File.ReadAllBytes(Path.Combine(directory, "second.bin")));
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "report.json")));
            Assert.Equal(
                ["first", "second"],
                report
                    .RootElement.GetProperty("outputs")
                    .EnumerateArray()
                    .Select(output => output.GetProperty("name").GetString())
            );
            Assert.DoesNotContain(Directory.EnumerateFiles(directory), path =>
                path.EndsWith(".tmp", StringComparison.Ordinal)
            );
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies bounded transfers without seek or one-buffer assumptions.</summary>
    [Fact]
    public void ShouldUseBoundedChunksWhenLargeSourceIsNonseekable()
    {
        // Given: A large nonseekable source that yields fragmented reads.
        byte[] content = new byte[(64 * 1024 * 2) + 17];
        Array.Fill(content, (byte)0x2A);
        string directory = CreateTestDirectory();
        try
        {
            ArtifactPublicationPlan plan = CreatePlan(directory, "first");
            using FragmentedReadStream source = new(content, 4093);
            using ArtifactPublicationTransaction transaction = CreateFileSystemTransaction(plan);

            // When: The source is staged and its single-output transaction is committed.
            ArtifactReference output = transaction.StageOutput("first", source, checked((ulong)content.LongLength));
            transaction.Commit(CreateReport([output]));

            // Then: Transfer requests stay bounded and the published digest and bytes are exact.
            Assert.InRange(source.MaximumRequestedByteCount, 1, 64 * 1024);
            Assert.Equal(Convert.ToHexStringLower(SHA256.HashData(content)), output.Sha256);
            Assert.Equal(content, File.ReadAllBytes(Path.Combine(directory, "first.bin")));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies staging creates a missing, contained destination parent.</summary>
    [Fact]
    public void ShouldCreateNestedDestinationWhenDeclaredParentIsAbsent()
    {
        // Given: A plan targeting an output beneath a missing contained parent directory.
        string directory = CreateTestDirectory();
        try
        {
            OutputDeclaration declaration = new(
                "first",
                "kamerton:test_first:1.0",
                "application/octet-stream",
                "outputs/nested/first.bin"
            );
            ArtifactPublicationPlan plan = new(
                directory,
                Path.Combine(directory, "report.json"),
                [new ArtifactPublicationTarget(declaration, Path.Combine(directory, "nested", "first.bin"))]
            );
            using ArtifactPublicationTransaction transaction = CreateFileSystemTransaction(plan);
            ArtifactReference output = transaction.StageOutput("first", new MemoryStream([1], writable: false), 1);

            // When: The staged output is committed.
            transaction.Commit(CreateReport([output]));

            // Then: The nested parent and exact output bytes are published.
            Assert.Equal([1], File.ReadAllBytes(Path.Combine(directory, "nested", "first.bin")));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies commit is a terminal state.</summary>
    [Fact]
    public void ShouldRejectFurtherOperationsWhenTransactionIsCommitted()
    {
        // Given: A transaction that has already committed its only staged output.
        string directory = CreateTestDirectory();
        try
        {
            ArtifactPublicationTransaction transaction = CreateFileSystemTransaction(CreatePlan(directory, "first"));
            ArtifactReference output = transaction.StageOutput("first", new MemoryStream([1], writable: false), 1);
            transaction.Commit(CreateReport([output]));

            // When: Abort, recommit, and restage are attempted.
            void AbortAfterCommit()
            {
                transaction.Abort();
            }

            void CommitAfterCommit()
            {
                transaction.Commit(CreateReport([output]));
            }

            void StageAfterCommit()
            {
                transaction.StageOutput("first", new MemoryStream([1]), 1);
            }

            // Then: Every post-commit operation is rejected as invalid.
            Assert.Throws<InvalidOperationException>(AbortAfterCommit);
            Assert.Throws<InvalidOperationException>(CommitAfterCommit);
            Assert.Throws<InvalidOperationException>(StageAfterCommit);
            transaction.Dispose();
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}
