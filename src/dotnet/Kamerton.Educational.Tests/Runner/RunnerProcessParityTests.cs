using System;
using System.Collections.Generic;
using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Kamerton.Educational.Runner;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.Runner;

/// <summary>Verifies parity through the actual built runner process boundary.</summary>
public sealed class RunnerProcessParityTests
{
    private const int LinuxTextFileBusyErrorCode = 26;
    private const int MaxBusyTextStartAttempts = 5;
    private static readonly Lock DeploymentAndStartLock = new();
    private static readonly TimeSpan BusyTextRetryDelay = TimeSpan.FromMilliseconds(20);
    private static readonly TimeSpan ChildExitTimeout = TimeSpan.FromMinutes(1);
    private static readonly TimeSpan ChildCleanupTimeout = TimeSpan.FromSeconds(10);

    /// <summary>Verifies argv, working-directory, exit, stdout, and report-byte parity.</summary>
    /// <param name="outcome">The supported shell outcome under test.</param>
    /// <param name="expectedExitCode">The exact protocol exit code.</param>
    /// <param name="expectsReport">Whether the outcome has a truthful report envelope.</param>
    [Theory]
    [InlineData("capabilities", 0, true, Label = "capabilities")]
    [InlineData("failed", 1, true, Label = "failed")]
    [InlineData("configuration-error", 2, true, Label = "configuration-error")]
    [InlineData("format-error", 4, false, Label = "format-error")]
    public async Task ShouldMatchInProcessEvidenceWhenBuiltRunnerExecutes(
        string outcome,
        int expectedExitCode,
        bool expectsReport
    )
    {
        // Given: Equivalent in-process and built-process invocations for one outcome
        string request = RequestFor(outcome);
        string processDirectory = RunnerTestContext.CreateTestDirectory();
        string inProcessDirectory = RunnerTestContext.CreateTestDirectory();
        try
        {
            string verb = outcome == "capabilities" ? "capabilities" : "selftest";
            string processReportPath = PrepareInvocation(processDirectory, request);
            string inProcessReportPath = RunnerTestContext.PrepareOutput(inProcessDirectory);
            int inProcessExitCode = RunnerTestContext.Run(inProcessDirectory, request, inProcessReportPath, verb);

            // When: The canonical built runner alias executes the request
            ProcessResult process = await RunBuiltAppHost(processDirectory, verb);

            // Then: Exit, streams, and any report bytes match in-process evidence
            Assert.Equal(expectedExitCode, inProcessExitCode);
            Assert.Equal(expectedExitCode, process.ExitCode);
            Assert.Equal(string.Empty, process.StandardOutput);
            Assert.Equal(string.Empty, process.StandardError);
            Assert.Equal(expectsReport, File.Exists(processReportPath));
            Assert.Equal(expectsReport, File.Exists(inProcessReportPath));
            if (expectsReport)
            {
                byte[] processReport = File.ReadAllBytes(processReportPath);
                using JsonDocument currentReport = JsonDocument.Parse(processReport);
                CapabilityReportAssertions.RequireCurrentProvenance(currentReport.RootElement);
                if (outcome == "capabilities")
                {
                    AssertProducerIdentitiesMatch(inProcessReportPath, processReportPath);
                }

                Assert.Equal(File.ReadAllBytes(inProcessReportPath), processReport);
            }

            if (outcome == "capabilities")
            {
                Assert.Equal(
                    File.ReadAllBytes(Path.Combine(inProcessDirectory, "outputs", "capability.json")),
                    File.ReadAllBytes(Path.Combine(processDirectory, "outputs", "capability.json"))
                );
            }
        }
        finally
        {
            Directory.Delete(processDirectory, recursive: true);
            Directory.Delete(inProcessDirectory, recursive: true);
        }
    }

    private static string RequestFor(string outcome)
    {
        return outcome switch
        {
            "capabilities" => RunnerTestContext
                .RequestJson.Replace("\"verb\":\"selftest\"", "\"verb\":\"capabilities\"", StringComparison.Ordinal)
                .Replace(
                    "\"expected_outputs\":[]",
                    "\"expected_outputs\":[{\"name\":\"capability_evidence\","
                        + "\"contract_id\":\"kamerton:engine_protocol:1.0\","
                        + "\"media_type\":\"application/json\","
                        + "\"path\":\"outputs/capability.json\"}]",
                    StringComparison.Ordinal
                ),
            "failed" => RunnerTestContext.RequestJson,
            "configuration-error" => RunnerTestContext.RequestJson.Replace(
                "\"compute_dtype\":\"fp32\"",
                "\"compute_dtype\":\"bf16\"",
                StringComparison.Ordinal
            ),
            "format-error" => RunnerTestContext.RequestJson[..^1],
            _ => throw new ArgumentOutOfRangeException(nameof(outcome)),
        };
    }

    private static string PrepareInvocation(string directory, string request)
    {
        File.WriteAllBytes(Path.Combine(directory, "request.json"), Encoding.UTF8.GetBytes(request));
        return RunnerTestContext.PrepareOutput(directory);
    }

    internal static async Task<ProcessResult> RunBuiltAppHost(
        string workingDirectory,
        string verb,
        IReadOnlyDictionary<string, string?>? environment = null
    )
    {
        string canonicalExecutable = CanonicalEngineExecutable();
        string isolatedDirectory = RunnerTestContext.CreateTestDirectory();
        try
        {
            string executable = Path.Combine(isolatedDirectory, Path.GetFileName(canonicalExecutable));
            ProcessStartInfo start = CreateProcessStart(executable, workingDirectory, verb);
            foreach ((string name, string? value) in environment ?? new Dictionary<string, string?>())
            {
                if (value is null)
                {
                    start.Environment.Remove(name);
                }
                else
                {
                    start.Environment[name] = value;
                }
            }

            using Process process = StartIsolatedRunner(canonicalExecutable, isolatedDirectory, start);
            Task<string> standardOutput = process.StandardOutput.ReadToEndAsync();
            Task<string> standardError = process.StandardError.ReadToEndAsync();
            try
            {
                await process.WaitForExitAsync().WaitAsync(ChildExitTimeout);
            }
            catch (TimeoutException)
            {
                if (!process.HasExited)
                {
                    process.Kill(entireProcessTree: true);
                    await process.WaitForExitAsync().WaitAsync(ChildCleanupTimeout);
                }

                throw;
            }

            return new ProcessResult(
                process.ExitCode,
                await standardOutput.WaitAsync(ChildCleanupTimeout),
                await standardError.WaitAsync(ChildCleanupTimeout)
            );
        }
        finally
        {
            Directory.Delete(isolatedDirectory, recursive: true);
        }
    }

    internal static Process StartIsolatedRunner(
        string canonicalExecutable,
        string isolatedDirectory,
        ProcessStartInfo start
    )
    {
        // A concurrent Unix fork can inherit another deployment's writable apphost descriptor until exec.
        // Keep every fixture copy and process start in one scope; running children and their waits stay parallel.
        lock (DeploymentAndStartLock)
        {
            PopulateIsolatedRunnerLayout(canonicalExecutable, isolatedDirectory);
            return StartProcessWithBusyTextRetry(() => Process.Start(start), Thread.Sleep);
        }
    }

    internal static Process StartProcessUnderDeploymentGate(ProcessStartInfo start)
    {
        lock (DeploymentAndStartLock)
        {
            return Process.Start(start)
                ?? throw new InvalidOperationException("Process-channel fixture did not start.");
        }
    }

    internal static Process StartProcessWithBusyTextRetry(Func<Process?> startProcess, Action<TimeSpan> waitBeforeRetry)
    {
        for (int attempt = 1; ; attempt++)
        {
            try
            {
                return startProcess() ?? throw new InvalidOperationException("The built runner process did not start.");
            }
            catch (Win32Exception error)
                when (OperatingSystem.IsLinux()
                    && error.NativeErrorCode == LinuxTextFileBusyErrorCode
                    && attempt < MaxBusyTextStartAttempts
                )
            {
                waitBeforeRetry(BusyTextRetryDelay);
            }
        }
    }

    private static ProcessStartInfo CreateProcessStart(string executable, string workingDirectory, string verb)
    {
        ProcessStartInfo start = new(executable)
        {
            CreateNoWindow = true,
            RedirectStandardError = true,
            RedirectStandardOutput = true,
            UseShellExecute = false,
            WorkingDirectory = workingDirectory,
        };
        start.ArgumentList.Add(verb);
        start.ArgumentList.Add("--request");
        start.ArgumentList.Add("request.json");
        start.ArgumentList.Add("--report");
        start.ArgumentList.Add(Path.Combine("outputs", "report.json"));
        return start;
    }

    internal static string CanonicalEngineExecutable()
    {
        string frameworkDirectory = Path.TrimEndingDirectorySeparator(AppContext.BaseDirectory);
        string targetFramework = Path.GetFileName(frameworkDirectory);
        string configuration = Path.GetFileName(
            Path.GetDirectoryName(frameworkDirectory)
                ?? throw new InvalidOperationException("Test configuration directory is absent.")
        );
        string binaryRoot = Path.GetFullPath(Path.Combine(frameworkDirectory, "..", "..", ".."));
        string aliasName = OperatingSystem.IsWindows()
            ? "kamerton-engine-dotnet_educational.exe"
            : "kamerton-engine-dotnet_educational";
        string appHostName = OperatingSystem.IsWindows()
            ? "Kamerton.Educational.Runner.exe"
            : "Kamerton.Educational.Runner";
        string outputDirectory = Path.Combine(
            binaryRoot,
            "Kamerton.Educational.Runner",
            configuration,
            targetFramework
        );
        string alias = Path.Combine(outputDirectory, aliasName);
        string appHost = Path.Combine(outputDirectory, appHostName);
        Assert.True(File.Exists(alias), $"Canonical built engine alias is absent: {alias}");
        Assert.True(File.Exists(appHost), $"Built runner apphost is absent: {appHost}");
        Assert.Equal(File.ReadAllBytes(appHost), File.ReadAllBytes(alias));
        return alias;
    }

    private static void PopulateIsolatedRunnerLayout(string canonicalExecutable, string isolatedDirectory)
    {
        string sourceDirectory = Path.GetDirectoryName(canonicalExecutable)
            ?? throw new InvalidOperationException("Canonical runner directory is absent.");
        string loadedAssembly = typeof(EducationalRunnerHost).Assembly.Location;
        string testOutputDirectory = Path.GetDirectoryName(loadedAssembly)
            ?? throw new InvalidOperationException("Test output directory is absent.");
        string loadedFileName = Path.GetFileName(loadedAssembly);
        string entryPrefix = Path.GetFileNameWithoutExtension(loadedFileName) + ".Runner";
        string canonicalFileName = Path.GetFileName(canonicalExecutable);
        foreach (string source in Directory.EnumerateFiles(sourceDirectory))
        {
            string fileName = Path.GetFileName(source);
            if (string.Equals(fileName, loadedFileName, StringComparison.Ordinal))
            {
                continue;
            }

            // Use test-output Kamerton assemblies so child runner processes execute the same
            // Coverlet-instrumented binaries as in-process tests.
            string testAssembly = Path.Combine(testOutputDirectory, fileName);
            string resolvedSource =
                fileName.StartsWith("Kamerton.", StringComparison.Ordinal)
                && fileName.EndsWith(".dll", StringComparison.Ordinal)
                && File.Exists(testAssembly)
                    ? testAssembly
                    : source;

            string destination = Path.Combine(isolatedDirectory, fileName);
            bool copyLocally =
                OperatingSystem.IsWindows()
                || string.Equals(fileName, canonicalFileName, StringComparison.Ordinal)
                || fileName.StartsWith(entryPrefix, StringComparison.Ordinal);
            if (copyLocally)
            {
                File.Copy(resolvedSource, destination);
            }
            else
            {
                File.CreateSymbolicLink(destination, resolvedSource);
            }
        }

        // Coverage instrumentation changes the producer assembly's authenticated byte identity.
        File.Copy(loadedAssembly, Path.Combine(isolatedDirectory, loadedFileName), overwrite: true);
    }

    private static void AssertProducerIdentitiesMatch(string inProcessReportPath, string processReportPath)
    {
        using JsonDocument inProcess = JsonDocument.Parse(File.ReadAllBytes(inProcessReportPath));
        using JsonDocument process = JsonDocument.Parse(File.ReadAllBytes(processReportPath));
        string loadedAssembly = typeof(EducationalRunnerHost).Assembly.Location;
        string loadedIdentity = Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(loadedAssembly)));
        foreach (JsonElement report in new[] { inProcess.RootElement, process.RootElement })
        {
            JsonElement rows = report.GetProperty("capabilities").GetProperty("predicate_rows");
            Assert.NotEmpty(rows.EnumerateArray());
            Assert.All(rows.EnumerateArray(), row =>
            {
                JsonElement reference = row.GetProperty("evidence_reference");
                if (row.GetProperty("predicate_value").ValueKind == JsonValueKind.String)
                {
                    Assert.Equal("not_claimed", row.GetProperty("predicate_value").GetString());
                    Assert.Equal(JsonValueKind.Null, reference.ValueKind);
                    Assert.False(string.IsNullOrWhiteSpace(row.GetProperty("missing_proof").GetString()));
                }
                else
                {
                    Assert.Equal(loadedIdentity, reference.GetProperty("producer_identity_sha256").GetString());
                }
            });
        }
    }

    internal sealed record ProcessResult(int ExitCode, string StandardOutput, string StandardError);
}
