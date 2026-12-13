using System.Collections.Generic;
using System.IO;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Runner;
using Kamerton.SnapshotArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.Backward;

/// <summary>
/// Ordinary process assertions with explicit UNIT-FIXTURE source facts, never build-linkage evidence.
/// </summary>
internal static class BackwardCacheTestContext
{
    internal static Dictionary<string, string?> FixtureEnvironment =>
        new()
        {
            [SnapshotSourceContext.CommitEnvironmentVariable] = new string('1', 40),
            [SnapshotSourceContext.TreeEnvironmentVariable] = new string('2', 40),
        };

    internal static void RequireSuccess(
        ForwardOperationTestContext context,
        RunnerProcessParityTests.ProcessResult result
    )
    {
        Assert.True(
            result.ExitCode == 0,
            File.Exists(context.ReportPath) ? File.ReadAllText(context.ReportPath) : result.StandardError
        );
        Assert.Empty(result.StandardOutput);
        Assert.Empty(result.StandardError);
        context.RequireUnchangedInputs();
    }
}
