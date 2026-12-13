using System;
using System.IO;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.RunnerSupport;
using Xunit;
using static Kamerton.Educational.Tests.Artifact.Publication.ArtifactPublicationTestContext;

namespace Kamerton.Educational.Tests.Artifact;

/// <summary>Adversarial tests for staged and published filesystem byte identity.</summary>
public sealed class FileSystemArtifactIntegrityTests
{
    /// <summary>Verifies a staged-path mutation cannot commit an otherwise valid report.</summary>
    /// <param name="attack">The same-principal staged-path attack.</param>
    [Theory]
    [InlineData("mutate", Label = "mutate_existing_staged_file")]
    [InlineData("replace", Label = "replace_staged_file")]
    public void ShouldCommitNoReportWhenStagedFilesystemBytesAreChanged(string attack)
    {
        // Given: A staged output whose temporary file is mutated or replaced in place.
        string directory = CreateTestDirectory();
        string? stagedPath = null;
        try
        {
            ArtifactPublicationPlan plan = CreatePlan(directory, "first");
            using ArtifactPublicationTransaction transaction = CreateFileSystemTransaction(plan);
            ArtifactReference output = transaction.StageOutput(
                "first",
                new MemoryStream([1, 2, 3], writable: false),
                3
            );
            stagedPath = Assert.Single(Directory.EnumerateFiles(directory, "first.bin.*.tmp"));
            byte[] adversarialBytes = [9, 8, 7];
            ApplyAttack(stagedPath, adversarialBytes, attack);

            // When: The transaction attempts to commit the matching report.
            void Act()
            {
                transaction.Commit(CreateReport([output]));
            }

            // Then: Commit preserves the adversarial stage for recovery and publishes nothing.
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(Act);
            Assert.Equal(ArtifactWriteException.OutputCleanupFailed, error.Code);
            Assert.Empty(error.RecoveredPublishedPaths);
            Assert.Equal([stagedPath], error.ManualRecoveryPaths);
            Assert.Contains(stagedPath, error.Message, StringComparison.Ordinal);
            Assert.Equal(adversarialBytes, File.ReadAllBytes(stagedPath));
            Assert.False(File.Exists(Path.Combine(directory, "first.bin")));
            Assert.False(File.Exists(Path.Combine(directory, "report.json")));
        }
        finally
        {
            if (stagedPath is not null && File.Exists(stagedPath))
            {
                File.Delete(stagedPath);
            }

            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies cleanup preserves a final path changed after completed publication.</summary>
    [Fact]
    public void ShouldRequireManualRecoveryWhenPublishedFilesystemBytesAreChanged()
    {
        // Given: A published artifact whose destination bytes are changed after publication.
        string directory = CreateTestDirectory();
        string destination = Path.Combine(directory, "artifact.bin");
        try
        {
            FileSystemStagedArtifactStore store = new();
            StagedArtifact artifact = store.Stage(destination, new MemoryStream([1], writable: false), 1, "artifact");
            store.Publish(artifact);
            File.WriteAllBytes(destination, [9]);

            // When: The store attempts to delete the changed publication.
            void Act()
            {
                store.Delete(artifact);
            }

            // Then: Deletion preserves the changed destination and requires manual recovery.
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(Act);
            Assert.Equal(ArtifactWriteException.OutputCleanupFailed, error.Code);
            Assert.Equal([destination], error.ManualRecoveryPaths);
            Assert.Equal([9], File.ReadAllBytes(destination));
        }
        finally
        {
            if (File.Exists(destination))
            {
                File.Delete(destination);
            }

            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies failed-stage cleanup reports its otherwise private exact path.</summary>
    [Fact]
    public void ShouldReportExactManualPathWhenFailedStageCleanupThrows()
    {
        // Given: A filesystem store whose failed-stage cleanup hook throws at its exact path.
        string directory = CreateTestDirectory();
        string? stagedPath = null;
        try
        {
            FileSystemStagedArtifactStore store = new(path =>
            {
                stagedPath = path;
                throw new IOException("Injected failed-stage cleanup failure.");
            });

            // When: An undersized source triggers staging cleanup.
            void Act()
            {
                store.Stage(
                    Path.Combine(directory, "artifact.bin"),
                    new MemoryStream([1], writable: false),
                    2,
                    "artifact"
                );
            }

            // Then: Staging reports the surviving temporary path for manual recovery.
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(Act);
            string exactPath = Assert.IsType<string>(stagedPath);
            Assert.Equal(ArtifactWriteException.OutputCleanupFailed, error.Code);
            Assert.Equal([exactPath], error.ManualRecoveryPaths);
            Assert.True(File.Exists(exactPath));
        }
        finally
        {
            if (stagedPath is not null && File.Exists(stagedPath))
            {
                File.Delete(stagedPath);
            }

            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies a directory replacement is never mistaken for an absent failed stage.</summary>
    [Fact]
    public void ShouldRequireManualRecoveryWhenFailedStageIsReplacedByDirectory()
    {
        // Given: A filesystem store whose failed stage is replaced by a directory during cleanup.
        string directory = CreateTestDirectory();
        string? stagedPath = null;
        try
        {
            FileSystemStagedArtifactStore store = new(path =>
            {
                stagedPath = path;
                File.Delete(path);
                Directory.CreateDirectory(path);
                FileSystemArtifactBytes.RemoveFailedStage(path);
            });

            // When: An undersized source triggers staging cleanup.
            void Act()
            {
                store.Stage(
                    Path.Combine(directory, "artifact.bin"),
                    new MemoryStream([1], writable: false),
                    2,
                    "artifact"
                );
            }

            // Then: Staging reports and preserves the replacement directory for manual recovery.
            ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(Act);
            string exactPath = Assert.IsType<string>(stagedPath);
            Assert.Equal(ArtifactWriteException.OutputCleanupFailed, error.Code);
            Assert.Equal([exactPath], error.ManualRecoveryPaths);
            Assert.True(Directory.Exists(exactPath));
        }
        finally
        {
            if (stagedPath is not null && Directory.Exists(stagedPath))
            {
                Directory.Delete(stagedPath);
            }

            Directory.Delete(directory, recursive: true);
        }
    }

    private static void ApplyAttack(string path, byte[] content, string attack)
    {
        if (string.Equals(attack, "replace", StringComparison.Ordinal))
        {
            File.Delete(path);
        }
        else if (!string.Equals(attack, "mutate", StringComparison.Ordinal))
        {
            throw new ArgumentOutOfRangeException(nameof(attack));
        }

        File.WriteAllBytes(path, content);
    }
}
