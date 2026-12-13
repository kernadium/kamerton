using System;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using Xunit;

namespace Kamerton.Educational.Tests.Runner;

/// <summary>Checks concurrent actual-runner deployments and lock release on failed preparation or launch.</summary>
public sealed class RunnerProcessDeploymentTests
{
    // Includes scheduling and serialized deployment before the child process watchdog starts.
    private static readonly TimeSpan DeploymentTimeout = TimeSpan.FromMinutes(2);

    /// <summary>Separate private apphosts can run concurrently without executable-writer inheritance.</summary>
    [Fact]
    public async Task ShouldRetainIndependentReportsWhenActualRunnerDeploymentsOverlap()
    {
        // Given: Simultaneous callers using the existing real-process fixture and independent request directories.
        Task[] requests =
        [
            .. Enumerable.Range(0, 32).Select(_ => Task.Run(RunOrdinaryRequest, TestContext.Current.CancellationToken)),
        ];

        // When: Copy/start admission overlaps while child execution remains independent.
        await Task.WhenAll(requests).WaitAsync(DeploymentTimeout, TestContext.Current.CancellationToken);

        // Then: Every caller has verified its actual report; no retry or swallowed launch error was used.
        Assert.All(requests, request => Assert.True(request.IsCompletedSuccessfully));
    }

    /// <summary>Both copy and Process.Start exceptions leave subsequent callers able to enter deployment.</summary>
    [Theory]
    [InlineData(false, Label = "copy-failure-releases-gate")]
    [InlineData(true, Label = "start-failure-releases-gate")]
    public async Task ShouldReleaseDeploymentGateWhenPreparationOrLaunchThrows(bool launchFailure)
    {
        // Given: A private layout whose source directory or executable is deliberately missing.
        string source = RunnerTestContext.CreateTestDirectory();
        string destination = RunnerTestContext.CreateTestDirectory();
        try
        {
            string executable = Path.Combine(source, "missing-executable");
            string copySource = launchFailure ? executable : Path.Combine(source, "missing-directory", "runner");
            ProcessStartInfo start = new(executable) { UseShellExecute = false };

            // When: The deployment fails inside the same critical section as real apphost launch.
            Exception? error = Record.Exception(() =>
                RunnerProcessParityTests.StartIsolatedRunner(copySource, destination, start)
            );

            // Then: The exact failure escapes, and a different thread can subsequently launch and verify a real runner.
            if (launchFailure)
            {
                Assert.IsType<Win32Exception>(error);
            }
            else
            {
                Assert.IsType<DirectoryNotFoundException>(error);
            }
            await Task
                .Factory.StartNew(
                    RunOrdinaryRequest,
                    TestContext.Current.CancellationToken,
                    TaskCreationOptions.LongRunning,
                    TaskScheduler.Default
                )
                .Unwrap()
                .WaitAsync(DeploymentTimeout, TestContext.Current.CancellationToken);
        }
        finally
        {
            Directory.Delete(source, recursive: true);
            Directory.Delete(destination, recursive: true);
        }
    }

    private static async Task RunOrdinaryRequest()
    {
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            File.WriteAllBytes(
                Path.Combine(directory, "request.json"),
                Encoding.UTF8.GetBytes(RunnerTestContext.RequestJson)
            );
            string reportPath = RunnerTestContext.PrepareOutput(directory);
            RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
                directory,
                "selftest"
            );
            Assert.Equal(1, result.ExitCode);
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
            Assert.Equal("selftest", report.RootElement.GetProperty("verb").GetString());
            Assert.Equal(
                "operation_not_implemented",
                report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
            );
            Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}
