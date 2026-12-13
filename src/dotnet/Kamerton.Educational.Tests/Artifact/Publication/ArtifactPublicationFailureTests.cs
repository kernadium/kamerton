using System;
using System.IO;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.RunnerSupport;
using Kamerton.TestSupport.Streams;
using Xunit;
using static Kamerton.Educational.Tests.Artifact.Publication.ArtifactPublicationTestContext;

namespace Kamerton.Educational.Tests.Artifact.Publication;

/// <summary>Verifies artifact-set rejection, cleanup, and create-once preflight.</summary>
public sealed class ArtifactPublicationFailureTests
{
    /// <summary>Verifies preflight prevents a partial set when any final path is occupied.</summary>
    [Fact]
    public void ShouldPublishNothingWhenDestinationExistsBeforeCommit()
    {
        // Given: A two-output transaction with one final destination already occupied.
        string directory = CreateTestDirectory();
        try
        {
            ArtifactPublicationPlan plan = CreatePlan(directory, "first", "second");
            using ArtifactPublicationTransaction transaction = CreateFileSystemTransaction(plan);
            ArtifactReference first = transaction.StageOutput("first", new MemoryStream([1], writable: false), 1);
            ArtifactReference second = transaction.StageOutput("second", new MemoryStream([2], writable: false), 1);
            File.WriteAllBytes(Path.Combine(directory, "second.bin"), [9]);

            // When: The complete staged output set is committed.
            void Act()
            {
                transaction.Commit(CreateReport([first, second]));
            }

            // Then: Commit refuses atomically and preserves only the incumbent destination.
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(Act);
            Assert.Equal(ArtifactWriteException.OutputAlreadyExists, error.Code);
            Assert.False(File.Exists(Path.Combine(directory, "first.bin")));
            Assert.Equal([9], File.ReadAllBytes(Path.Combine(directory, "second.bin")));
            Assert.False(File.Exists(Path.Combine(directory, "report.json")));
            Assert.Single(Directory.EnumerateFiles(directory));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies source failure aborts and removes every staged sibling.</summary>
    [Fact]
    public void ShouldCleanStagingWhenOutputSourceFails()
    {
        // Given: A transaction with one staged output and a second source that fails on read.
        string directory = CreateTestDirectory();
        try
        {
            ArtifactPublicationPlan plan = CreatePlan(directory, "first", "second");
            using ArtifactPublicationTransaction transaction = CreateFileSystemTransaction(plan);
            transaction.StageOutput("first", new MemoryStream([1], writable: false), 1);
            using FragmentedReadStream source = new([2, 3], fragmentByteCount: 1, failAfterFirstRead: true);

            // When: The failing source is staged as the remaining output.
            void Act()
            {
                transaction.StageOutput("second", source, 2);
            }

            // Then: Staging propagates the I/O failure, removes staging, and aborts the transaction.
            Assert.Throws<IOException>(Act);
            Assert.Empty(Directory.EnumerateFiles(directory));
            void ActAfterAbort()
            {
                transaction.StageOutput("second", new MemoryStream([2]), 1);
            }

            Assert.Throws<InvalidOperationException>(ActAfterAbort);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies both short and trailing sources leave no published or staged bytes.</summary>
    /// <param name="sourceByteCount">The number of bytes exposed by the source.</param>
    /// <param name="declaredByteCount">The authenticated extent requested by the producer.</param>
    [Theory]
    [InlineData(1, 2, Label = "short")]
    [InlineData(2, 1, Label = "trailing")]
    public void ShouldPublishNothingWhenSourceExtentDiffersFromDeclaration(int sourceByteCount, int declaredByteCount)
    {
        // Given: A source whose actual extent differs from its authenticated declaration.
        string directory = CreateTestDirectory();
        try
        {
            byte[] content = new byte[sourceByteCount];
            using ArtifactPublicationTransaction transaction = CreateFileSystemTransaction(
                CreatePlan(directory, "first")
            );

            // When: The mismatched source is staged.
            void Act()
            {
                transaction.StageOutput(
                    "first",
                    new MemoryStream(content, writable: false),
                    checked((ulong)declaredByteCount)
                );
            }

            // Then: Staging fails without leaving published or temporary bytes.
            Assert.Throws<IOException>(Act);
            Assert.Empty(Directory.EnumerateFiles(directory));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies report evidence cannot relabel the staged digest.</summary>
    [Fact]
    public void ShouldPublishNothingWhenReportDigestDiffersFromStagedOutput()
    {
        // Given: A staged output whose report reference is relabeled with another digest.
        string directory = CreateTestDirectory();
        try
        {
            using ArtifactPublicationTransaction transaction = CreateFileSystemTransaction(
                CreatePlan(directory, "first")
            );
            ArtifactReference output = transaction.StageOutput("first", new MemoryStream([1], writable: false), 1);
            ArtifactReference relabeled = output with { Sha256 = new string('0', 64) };

            // When: The transaction commits the relabeled report.
            void Act()
            {
                transaction.Commit(CreateReport([relabeled]));
            }

            // Then: Commit rejects the output-set mismatch and removes all staged bytes.
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(Act);
            Assert.Equal(ArtifactWriteException.OutputSetMismatch, error.Code);
            Assert.Empty(Directory.EnumerateFiles(directory));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies exact ordered-set membership before report staging.</summary>
    /// <param name="defect">The membership defect to inject.</param>
    [Theory]
    [InlineData("missing", Label = "missing")]
    [InlineData("extra", Label = "extra")]
    [InlineData("duplicate", Label = "duplicate")]
    public void ShouldRejectOutputSetWhenMembershipIsInvalid(string defect)
    {
        // Given: A publication plan and staged set with a missing, extra, or duplicate member.
        string directory = CreateTestDirectory();
        try
        {
            string[] names = defect == "extra" ? ["first"] : ["first", "second"];
            using ArtifactPublicationTransaction transaction = CreateFileSystemTransaction(
                CreatePlan(directory, names)
            );
            ArtifactReference first = transaction.StageOutput("first", new MemoryStream([1], writable: false), 1);

            // When: The invalid membership operation is performed.
            void Act()
            {
                switch (defect)
                {
                    case "missing":
                        transaction.Commit(CreateReport([first]));
                        break;
                    case "extra":
                        transaction.StageOutput("extra", new MemoryStream([2]), 1);
                        break;
                    case "duplicate":
                        transaction.StageOutput("first", new MemoryStream([2]), 1);
                        break;
                    default:
                        throw new ArgumentOutOfRangeException(nameof(defect));
                }
            }

            // Then: The store rejects the set mismatch and removes all staged bytes.
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(Act);
            Assert.Equal(ArtifactWriteException.OutputSetMismatch, error.Code);
            Assert.Empty(Directory.EnumerateFiles(directory));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies report status and process exit cannot disagree at commit.</summary>
    [Fact]
    public void ShouldPublishNothingWhenReportStatusAndExitCodeDisagree()
    {
        // Given: An empty-output report with inconsistent refusal status and success exit code.
        string directory = CreateTestDirectory();
        try
        {
            using ArtifactPublicationTransaction transaction = CreateFileSystemTransaction(CreatePlan(directory));
            EngineReport report = CreateReport(
                [],
                ProtocolConstants.CapabilityRefusedStatus,
                ProtocolConstants.SuccessExitCode
            );

            // When: The transaction commits the inconsistent report.
            void Act()
            {
                transaction.Commit(report);
            }

            // Then: Commit rejects the report and publishes no bytes.
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(Act);
            Assert.Equal(ArtifactWriteException.OutputSetMismatch, error.Code);
            Assert.Empty(Directory.EnumerateFiles(directory));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}
