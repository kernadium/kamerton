using System;
using System.IO;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.InMemory;
using Xunit;
using static Kamerton.Educational.Tests.Artifact.Publication.ArtifactPublicationTestContext;

namespace Kamerton.Educational.Tests.Artifact.Publication;

/// <summary>Verifies best-effort recovery after a partially published artifact set.</summary>
public sealed class ArtifactPublicationRecoveryTests
{
    /// <summary>Verifies earlier publications are removed and a clean retry can commit.</summary>
    /// <param name="failAfterPublish">
    /// Whether the injected failure is surfaced after the second publish took effect.
    /// </param>
    [Theory]
    [InlineData(false, Label = "before_second_publish")]
    [InlineData(true, Label = "after_second_publish")]
    public void ShouldRestoreFreshDestinationsWhenLaterPublishFails(bool failAfterPublish)
    {
        // Given: A two-output in-memory transaction that fails on its second publish call.
        string directory = CreateTestDirectory();
        try
        {
            ArtifactPublicationPlan plan = CreatePlan(directory, "first", "second");
            InMemoryStagedArtifactStore innerStore = new(4 * 1024 * 1024);
            FaultInjectingStagedArtifactStore store = new(
                innerStore,
                failingPublishCall: 2,
                failAfterPublish,
                deleteFailureDestination: null
            );
            using ArtifactPublicationTransaction transaction = new(plan, store);
            (ArtifactReference first, ArtifactReference second) = StageTwoSingleByteOutputs(transaction);

            // When: The transaction commits the complete staged set.
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(() =>
                transaction.Commit(CreateReport([first, second]))
            );

            // Then: Commit restores fresh destinations and permits a clean retry.
            string firstDestination = Path.Combine(directory, "first.bin");
            string secondDestination = Path.Combine(directory, "second.bin");
            string[] expectedRecovered = failAfterPublish ? [firstDestination, secondDestination] : [firstDestination];
            Assert.Equal(ArtifactWriteException.OutputCommitFailed, error.Code);
            Assert.Equal(expectedRecovered, error.RecoveredPublishedPaths);
            Assert.Empty(error.ManualRecoveryPaths);
            Assert.Contains(firstDestination, error.Message, StringComparison.Ordinal);
            Assert.False(innerStore.ContainsPublished(firstDestination));
            Assert.False(innerStore.ContainsPublished(secondDestination));
            Assert.False(innerStore.ContainsPublished(Path.Combine(directory, "report.json")));

            using ArtifactPublicationTransaction retry = new(plan, store);
            (ArtifactReference retryFirst, ArtifactReference retrySecond) = StageTwoSingleByteOutputs(retry);
            retry.Commit(CreateReport([retryFirst, retrySecond]));
            Assert.True(innerStore.ContainsPublished(firstDestination));
            Assert.True(innerStore.ContainsPublished(secondDestination));
            Assert.True(innerStore.ContainsPublished(Path.Combine(directory, "report.json")));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies filesystem publication is physically undone before returning failure.</summary>
    [Fact]
    public void ShouldRemovePublishedFilesystemBytesWhenLaterPublishFails()
    {
        // Given: A filesystem transaction that fails before publishing its second output.
        string directory = CreateTestDirectory();
        try
        {
            ArtifactPublicationPlan plan = CreatePlan(directory, "first", "second");
            FaultInjectingStagedArtifactStore store = new(
                new FileSystemStagedArtifactStore(),
                failingPublishCall: 2,
                failAfterPublish: false,
                deleteFailureDestination: null
            );
            using ArtifactPublicationTransaction transaction = new(plan, store);
            (ArtifactReference first, ArtifactReference second) = StageTwoSingleByteOutputs(transaction);

            // When: The transaction commits the complete staged set.
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(() =>
                transaction.Commit(CreateReport([first, second]))
            );

            // Then: Commit reports the recovered first path and removes every filesystem artifact.
            string firstDestination = Path.Combine(directory, "first.bin");
            Assert.Equal([firstDestination], error.RecoveredPublishedPaths);
            Assert.Empty(error.ManualRecoveryPaths);
            Assert.Empty(Directory.EnumerateFiles(directory));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies an unremovable publication is named for exact manual recovery.</summary>
    [Fact]
    public void ShouldNameManualRecoveryPathWhenPublishedOutputCannotBeRemoved()
    {
        // Given: A second-publish failure whose cleanup cannot remove the first output.
        string directory = CreateTestDirectory();
        try
        {
            ArtifactPublicationPlan plan = CreatePlan(directory, "first", "second");
            string firstDestination = Path.Combine(directory, "first.bin");
            InMemoryStagedArtifactStore innerStore = new(4 * 1024 * 1024);
            FaultInjectingStagedArtifactStore store = new(
                innerStore,
                failingPublishCall: 2,
                failAfterPublish: false,
                deleteFailureDestination: firstDestination
            );
            using ArtifactPublicationTransaction transaction = new(plan, store);
            (ArtifactReference first, ArtifactReference second) = StageTwoSingleByteOutputs(transaction);

            // When: The transaction commits the complete staged set.
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(() =>
                transaction.Commit(CreateReport([first, second]))
            );

            // Then: Commit names the surviving first output for manual recovery.
            Assert.Equal(ArtifactWriteException.OutputCleanupFailed, error.Code);
            Assert.Empty(error.RecoveredPublishedPaths);
            Assert.Equal([firstDestination], error.ManualRecoveryPaths);
            Assert.Contains(firstDestination, error.Message, StringComparison.Ordinal);
            Assert.True(innerStore.ContainsPublished(firstDestination));
            Assert.False(innerStore.ContainsPublished(Path.Combine(directory, "second.bin")));
            Assert.False(innerStore.ContainsPublished(Path.Combine(directory, "report.json")));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies a post-effect report failure removes the commit marker before outputs.</summary>
    [Fact]
    public void ShouldRestoreFreshDestinationsWhenReportPublishTakesEffectThenFails()
    {
        // Given: A transaction whose report publish takes effect before its injected failure.
        string directory = CreateTestDirectory();
        try
        {
            ArtifactPublicationPlan plan = CreatePlan(directory, "first", "second");
            string reportDestination = Path.Combine(directory, "report.json");
            string firstDestination = Path.Combine(directory, "first.bin");
            string secondDestination = Path.Combine(directory, "second.bin");
            InMemoryStagedArtifactStore innerStore = new(4 * 1024 * 1024);
            FaultInjectingStagedArtifactStore store = new(
                innerStore,
                failingPublishCall: 3,
                failAfterPublish: true,
                deleteFailureDestination: null
            );
            using ArtifactPublicationTransaction transaction = new(plan, store);
            (ArtifactReference first, ArtifactReference second) = StageTwoSingleByteOutputs(transaction);

            // When: The transaction commits the complete staged set.
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(() =>
                transaction.Commit(CreateReport([first, second]))
            );

            // Then: Recovery removes the report marker before both referenced outputs.
            Assert.Equal([reportDestination, firstDestination, secondDestination], error.RecoveredPublishedPaths);
            Assert.Empty(error.ManualRecoveryPaths);
            Assert.False(innerStore.ContainsPublished(reportDestination));
            Assert.False(innerStore.ContainsPublished(firstDestination));
            Assert.False(innerStore.ContainsPublished(secondDestination));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies outputs remain intact if a published commit marker cannot be removed.</summary>
    [Fact]
    public void ShouldPreserveReferencedOutputsWhenPublishedReportCannotBeRemoved()
    {
        // Given: A post-effect report failure whose cleanup cannot remove the report marker.
        string directory = CreateTestDirectory();
        try
        {
            ArtifactPublicationPlan plan = CreatePlan(directory, "first", "second");
            string reportDestination = Path.Combine(directory, "report.json");
            string firstDestination = Path.Combine(directory, "first.bin");
            string secondDestination = Path.Combine(directory, "second.bin");
            InMemoryStagedArtifactStore innerStore = new(4 * 1024 * 1024);
            FaultInjectingStagedArtifactStore store = new(
                innerStore,
                failingPublishCall: 3,
                failAfterPublish: true,
                deleteFailureDestination: reportDestination
            );
            using ArtifactPublicationTransaction transaction = new(plan, store);
            (ArtifactReference first, ArtifactReference second) = StageTwoSingleByteOutputs(transaction);

            // When: The transaction commits the complete staged set.
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(() =>
                transaction.Commit(CreateReport([first, second]))
            );

            // Then: Recovery preserves the report and both outputs for coordinated manual recovery.
            Assert.Equal(ArtifactWriteException.OutputCleanupFailed, error.Code);
            Assert.Empty(error.RecoveredPublishedPaths);
            Assert.Equal([reportDestination, firstDestination, secondDestination], error.ManualRecoveryPaths);
            Assert.True(innerStore.ContainsPublished(reportDestination));
            Assert.True(innerStore.ContainsPublished(firstDestination));
            Assert.True(innerStore.ContainsPublished(secondDestination));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}
