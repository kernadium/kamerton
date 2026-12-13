using System;
using System.IO;
using System.Threading.Tasks;
using Xunit;

namespace Kamerton.TestSupport.Initialization;

/// <summary>Shared ordinary-init publication checks; callers supply their own engine invocation.</summary>
internal static class InitializationPublicationAssertions
{
    /// <summary>Checks the fresh seed/request pair before adding child-only process storage.</summary>
    internal static string PrepareProcessDirectory(string workingDirectory)
    {
        Assert.Equal(2, Directory.GetFiles(workingDirectory).Length);
        return CreateTemporaryDirectory(workingDirectory);
    }

    /// <summary>Creates a child-only temporary directory inside this run's owned test fixture.</summary>
    internal static string CreateTemporaryDirectory(string workingDirectory)
    {
        string directory = Path.Combine(workingDirectory, "temporary");
        Directory.CreateDirectory(directory);
        return directory;
    }

    /// <summary>Checks the exact process outcome, console silence and complete private-storage cleanup.</summary>
    internal static void AssertProcessOutcome(
        int expectedExit,
        int actualExit,
        string stdout,
        string stderr,
        string temporaryDirectory
    )
    {
        Assert.Equal(expectedExit, actualExit);
        Assert.Empty(stdout);
        Assert.Empty(stderr);
        Assert.Empty(Directory.EnumerateFileSystemEntries(temporaryDirectory));
    }

    /// <summary>
    /// Checks create-once refusal without replacing an existing descriptor or retaining private bytes.
    /// </summary>
    internal static async Task AssertPublicationConflictAsync(
        string workingDirectory,
        Func<string, string> outputPath,
        Func<string, Task<(int ExitCode, string StandardOutput, string StandardError)>> runEngine
    )
    {
        // Given: A fresh child-only temp directory and an existing final descriptor.
        string temporaryDirectory = CreateTemporaryDirectory(workingDirectory);
        byte[] existing = [0x12, 0x34];
        File.WriteAllBytes(outputPath("initial_optimizer_state"), existing);

        // When: The caller's ordinary engine refuses replacement of that output.
        (int exitCode, string stdout, string stderr) = await runEngine(temporaryDirectory);

        // Then: Existing bytes survive, earlier output does not escape and private leases close.
        AssertProcessOutcome(4, exitCode, stdout, stderr, temporaryDirectory);
        Assert.Equal(existing, File.ReadAllBytes(outputPath("initial_optimizer_state")));
        Assert.False(File.Exists(outputPath("initial_parameters")));
    }
}
