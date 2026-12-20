using System;
using System.Collections.Generic;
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

        // Then: Every caller has verified its actual report; no swallowed launch error was used.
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

    /// <summary>Transient Linux ETXTBSY retries Process.Start only up to the bound without re-copying.</summary>
    [Fact]
    public void ShouldRetryProcessStartOnlyOnLinuxTextFileBusyWhenTransientBusyOccurs()
    {
        // Given: A start delegate that throws Linux ETXTBSY (26) twice before returning a process.
        TimeSpan expectedDelay = TimeSpan.FromMilliseconds(20);
        int attempts = 0;
        List<TimeSpan> waits = [];
        using Process expected = Process.GetCurrentProcess();

        // When: The bounded ETXTBSY retry helper invokes the start delegate.
        Process? started = null;
        Exception? failure = Record.Exception(() =>
            started = RunnerProcessParityTests.StartProcessWithBusyTextRetry(
                () =>
                {
                    attempts++;
                    if (attempts < 3)
                    {
                        throw new Win32Exception(26);
                    }

                    return expected;
                },
                waits.Add
            )
        );

        // Then: Linux retries twice with exact 20 ms waits; other OSes propagate code 26 immediately with zero waits.
        if (OperatingSystem.IsLinux())
        {
            Assert.Null(failure);
            Assert.Same(expected, started);
            Assert.Equal(3, attempts);
            Assert.Equal([expectedDelay, expectedDelay], waits);
        }
        else
        {
            Win32Exception busy = Assert.IsType<Win32Exception>(failure);
            Assert.Equal(26, busy.NativeErrorCode);
            Assert.Equal(1, attempts);
            Assert.Empty(waits);
        }
    }

    /// <summary>Other launch errors fail immediately and persistent ETXTBSY propagates after the bound.</summary>
    [Theory]
    [InlineData(2, Label = "non-busy-propagates-immediately")]
    [InlineData(26, Label = "persistent-busy-propagates-after-bound")]
    public void ShouldPropagateLaunchErrorWhenErrorIsNotBusyOrRetriesAreExhausted(int nativeErrorCode)
    {
        // Given: A start delegate that always throws the selected native Win32Exception code.
        TimeSpan expectedDelay = TimeSpan.FromMilliseconds(20);
        int expectedAttempts = OperatingSystem.IsLinux() && nativeErrorCode == 26 ? 5 : 1;
        int expectedWaits = expectedAttempts - 1;
        int attempts = 0;
        List<TimeSpan> waits = [];

        // When: The bounded ETXTBSY retry helper invokes the failing start delegate.
        Win32Exception failure = Assert.Throws<Win32Exception>(() =>
            RunnerProcessParityTests.StartProcessWithBusyTextRetry(
                () =>
                {
                    attempts++;
                    throw new Win32Exception(nativeErrorCode);
                },
                waits.Add
            )
        );

        // Then: The exact native error propagates after the expected OS-scoped attempts and 20 ms waits.
        Assert.Equal(nativeErrorCode, failure.NativeErrorCode);
        Assert.Equal(expectedAttempts, attempts);
        Assert.Equal(Enumerable.Repeat(expectedDelay, expectedWaits), waits);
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
