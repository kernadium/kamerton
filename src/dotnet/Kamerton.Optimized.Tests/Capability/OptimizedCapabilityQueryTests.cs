using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels.Simd;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Capability;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Optimized.Tests.Capability;

/// <summary>Verifies dotnet_optimized capability evidence through its actual host boundary.</summary>
public sealed class OptimizedCapabilityQueryTests
{
    private const string OptimizedProviderRoute = "dotnet_optimized.cpu_simd.project_owned_simd";

    /// <summary>Proves dotnet_optimized has exactly the facts required to compose a valid result.</summary>
    [Fact]
    public void ShouldExposeExactOptimizedPredicateSetWhenRegistryIsRead()
    {
        // Given: The shared registry containing provider-qualified capability rows
        CapabilityPredicateRegistration[] registrations =
        [
            .. CapabilityRegistry.PredicateRegistrations.Where(registration =>
                registration.ProviderRouteId == OptimizedProviderRoute
            ),
        ];

        // When: dotnet_optimized's provider route is selected without importing dotnet_educational rows
        CapabilityPredicateRegistration[] dtypeRows =
        [
            .. registrations.Where(registration => registration.Dtype is not null),
        ];

        // Then: Six runtime dtype facts and three exact provider facts are registered
        Assert.Equal(9, registrations.Length);
        Assert.Equal(6, dtypeRows.Length);
        Assert.All(dtypeRows, registration => Assert.Equal("runtime_query", registration.EvaluationClassification));
        Assert.Equal(
            "runtime_query",
            CapabilityRegistry.DotNetOptimizedVectorInstructionRoutePresent.EvaluationClassification
        );
        Assert.Equal(
            "compile_target",
            CapabilityRegistry.DotNetOptimizedSoftwareManagedSharedMemoryRoutePresent.EvaluationClassification
        );
    }

    /// <summary>Proves the real host publishes its observed SIMD route and retained evidence.</summary>
    [Fact]
    public void ShouldPublishObservedSimdEvidenceWhenRealHostQueriesCapabilities()
    {
        // Given: A valid capability request reaching dotnet_optimized's real host
        Assert.True(SimdExecution.IsAvailable);
        using OptimizedCapabilityRun run = OptimizedCapabilityRun.InProcess(
            OptimizedRunnerTestContext.CapabilitiesRequestJson
        );

        // When: The committed evidence and report are independently parsed
        byte[] evidenceBytes = run.ReadEvidence();
        using JsonDocument evidence = JsonDocument.Parse(evidenceBytes);
        using JsonDocument report = run.ReadReport();

        // Then: The result binds the exact observed route without inferred hardware facts
        Assert.Equal(ProtocolConstants.SuccessExitCode, run.ExitCode);
        Assert.Equal(evidenceBytes, ProtocolJson.Canonicalize(evidenceBytes));
        VerifyOutputReference(report.RootElement, evidenceBytes);
        VerifyPresentRoute(evidence.RootElement, report.RootElement);
        JsonElement resident = report.RootElement.GetProperty("capabilities").GetProperty("resident_forward_sequence");
        Assert.Equal(2, resident.GetArrayLength());
        Assert.All(resident.EnumerateArray(), row =>
            Assert.Equal("implemented", row.GetProperty("status").GetString())
        );
        Assert.Equal(evidence.RootElement.GetProperty("resident_forward_sequence").GetRawText(), resident.GetRawText());
    }

    /// <summary>Proves an unavailable SIMD route remains successful false capability evidence.</summary>
    [Fact]
    public void ShouldPublishFalseFactsWhenRealHostHasHardwareIntrinsicsDisabled()
    {
        // Given: The built dotnet_optimized host starts with hardware intrinsics disabled
        using OptimizedCapabilityRun run = OptimizedCapabilityRun.BuiltProcess(
            OptimizedRunnerTestContext.CapabilitiesRequestJson,
            disableHardwareIntrinsics: true
        );

        // When: The resulting report and retained evidence are parsed
        using JsonDocument evidence = JsonDocument.Parse(run.ReadEvidence());
        using JsonDocument report = run.ReadReport();
        JsonElement device = Assert.Single(
            report.RootElement.GetProperty("capabilities").GetProperty("device_rows").EnumerateArray()
        );

        // Then: Query succeeds with false facts rather than manufacturing exit-five refusal
        Assert.Equal(ProtocolConstants.SuccessExitCode, run.ExitCode);
        Assert.Equal(JsonValueKind.Null, report.RootElement.GetProperty("refusal").ValueKind);
        Assert.False(VectorPredicate(report.RootElement).GetProperty("predicate_value").GetBoolean());
        Assert.False(device.GetProperty("dtype_capabilities")[1].GetProperty("library_accelerated").GetBoolean());
        Assert.Equal(
            "not_applicable",
            device.GetProperty("topology").GetProperty("wave_width").GetProperty("slot_state").GetString()
        );
        Assert.Empty(device.GetProperty("instruction_routes").EnumerateArray());
        JsonElement vectorRoute = evidence.RootElement.GetProperty("vector_route");
        Assert.False(vectorRoute.GetProperty("present").GetBoolean());
        Assert.False(vectorRoute.TryGetProperty("executed_operation_id", out _));
        Assert.False(vectorRoute.TryGetProperty("executed_vector_chunk_count", out _));
        Assert.False(vectorRoute.TryGetProperty("instruction_mechanism", out _));
        Assert.False(vectorRoute.TryGetProperty("lane_count", out _));
    }

    /// <summary>Proves malformed capability shapes are usage errors with no evidence.</summary>
    /// <param name="existing">The exact valid fragment to replace.</param>
    /// <param name="replacement">The invalid request fragment.</param>
    [Theory]
    [InlineData("\"configuration\":{}", "\"configuration\":{\"unknown\":true}", Label = "configuration-not-empty")]
    [InlineData(
        "\"expected_outputs\":[{\"name\":\"capability_evidence\",\"contract_id\":\"kamerton:engine_protocol:1.0\",\"media_type\":\"application/json\",\"path\":\"outputs/capability.json\"}]",
        "\"expected_outputs\":[]",
        Label = "output-missing"
    )]
    [InlineData(
        "\"media_type\":\"application/json\",\"path\":\"outputs/capability.json\"",
        "\"media_type\":\"application/octet-stream\",\"path\":\"outputs/capability.json\"",
        Label = "output-media-type"
    )]
    public void ShouldRejectMalformedCapabilityShapeWhenRealHostValidatesRequest(string existing, string replacement)
    {
        // Given: One invalid mutation of an otherwise valid capability request
        string invalidRequest = OptimizedRunnerTestContext.CapabilitiesRequestJson.Replace(
            existing,
            replacement,
            StringComparison.Ordinal
        );

        // When: The real host validates the verb-specific request shape
        using OptimizedCapabilityRun run = OptimizedCapabilityRun.InProcess(invalidRequest);
        using JsonDocument report = run.ReadReport();

        // Then: The malformed request is exit two and cannot publish capability evidence
        Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, run.ExitCode);
        CapabilityReportAssertions.RequireCurrentProvenance(report.RootElement);
        Assert.Equal(
            ProtocolConstants.UsageOrConfigurationErrorStatus,
            report.RootElement.GetProperty("status").GetString()
        );
        Assert.Equal(JsonValueKind.Null, report.RootElement.GetProperty("refusal").ValueKind);
        Assert.Equal(JsonValueKind.Null, report.RootElement.GetProperty("capabilities").ValueKind);
        Assert.False(File.Exists(run.EvidencePath));
    }

    /// <summary>The process fixture cannot substitute an absent or byte-different runner file.</summary>
    /// <param name="mutation">One isolated file identity defect.</param>
    /// <param name="exceptionType">The exact assertion raised by the defective identity.</param>
    [Theory]
    [InlineData("missing-source", typeof(Xunit.Sdk.TrueException), Label = "missing-canonical-file")]
    [InlineData("missing-copy", typeof(Xunit.Sdk.TrueException), Label = "missing-copied-file")]
    [InlineData("mismatch", typeof(Xunit.Sdk.EqualException), Label = "different-copied-bytes")]
    public void ShouldRefuseRunnerFileWhenCopiedIdentityIsInvalid(string mutation, Type exceptionType)
    {
        // Given: Scoped fixture files, never the built apphosts or shared build outputs.
        string directory = OptimizedRunnerTestContext.CreateDirectory();
        string canonical = Path.Combine(directory, "canonical");
        string copied = Path.Combine(directory, "copied");
        try
        {
            if (mutation != "missing-source")
            {
                File.WriteAllBytes(canonical, [1, 2, 3]);
            }

            if (mutation != "missing-copy")
            {
                File.WriteAllBytes(copied, mutation == "mismatch" ? [1, 2, 4] : [1, 2, 3]);
            }

            // When: The same guard used before launching the child checks the file pair.
            Exception refusal = Assert.Throws(exceptionType, () =>
                OptimizedCapabilityRun.RequireSameBytes(canonical, copied)
            );

            // Then: The exact missing-file or digest-equality guard fails closed before launch.
            Assert.NotEmpty(refusal.Message);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private static void VerifyOutputReference(JsonElement report, byte[] evidenceBytes)
    {
        _ = CapabilityReportAssertions.AssertSingleSuccessOutputIdentity(report, evidenceBytes);
    }

    private static void VerifyPresentRoute(JsonElement evidence, JsonElement report)
    {
        string producerIdentity = Convert.ToHexStringLower(
            SHA256.HashData(File.ReadAllBytes(typeof(OptimizedCapabilityAssessment).Assembly.Location))
        );
        Assert.Equal(producerIdentity, evidence.GetProperty("producer_identity_sha256").GetString());
        JsonElement capabilities = report.GetProperty("capabilities");
        JsonElement device = Assert.Single(capabilities.GetProperty("device_rows").EnumerateArray());
        Assert.Equal(9, capabilities.GetProperty("predicate_rows").GetArrayLength());
        Assert.All(capabilities.GetProperty("predicate_rows").EnumerateArray(), predicate =>
            Assert.StartsWith(
                OptimizedProviderRoute + ".",
                predicate.GetProperty("predicate_id").GetString(),
                StringComparison.Ordinal
            )
        );
        Assert.True(VectorPredicate(report).GetProperty("predicate_value").GetBoolean());
        Assert.Equal(
            "reported",
            device.GetProperty("topology").GetProperty("wave_width").GetProperty("slot_state").GetString()
        );
        Assert.Equal(
            SimdExecution.LaneCount.ToString(CultureInfo.InvariantCulture),
            device.GetProperty("topology").GetProperty("wave_width").GetProperty("value").GetString()
        );
        Assert.Empty(device.GetProperty("instruction_routes").EnumerateArray());
        Assert.All(device.GetProperty("dtype_capabilities").EnumerateArray(), row =>
            Assert.Equal("not_claimed", row.GetProperty("native_matrix_core_on_this_device").GetString())
        );
        foreach (JsonElement predicate in capabilities.GetProperty("predicate_rows").EnumerateArray())
        {
            if (predicate.GetProperty("predicate_value").ValueKind == JsonValueKind.String)
            {
                Assert.Equal("not_claimed", predicate.GetProperty("predicate_value").GetString());
                Assert.Equal(JsonValueKind.Null, predicate.GetProperty("evidence_reference").ValueKind);
                Assert.False(string.IsNullOrWhiteSpace(predicate.GetProperty("missing_proof").GetString()));
            }
        }
        Assert.NotEmpty(evidence.GetProperty("vector_route").GetProperty("instruction_mechanism").GetString()!);
        Assert.Equal("1", evidence.GetProperty("vector_route").GetProperty("executed_vector_chunk_count").GetString());
        Assert.Equal(
            OptimizedCapabilityAssessment.VectorProbeOperationId,
            evidence.GetProperty("vector_route").GetProperty("executed_operation_id").GetString()
        );
        Assert.Equal(3, evidence.GetProperty("provider_predicates").GetArrayLength());
        Assert.Equal(2, evidence.GetProperty("dtype_predicates").GetArrayLength());
        Assert.Equal(7, evidence.GetProperty("topology_queries").GetArrayLength());
        Assert.EndsWith(
            "|workers=" + ProcessorTopology.DefaultWorkerCount.ToString(CultureInfo.InvariantCulture),
            evidence.GetProperty("strict_scalar").GetProperty("executed_runtime_identity").GetString(),
            StringComparison.Ordinal
        );
    }

    private static JsonElement VectorPredicate(JsonElement report)
    {
        return Assert.Single(
            report.GetProperty("capabilities").GetProperty("predicate_rows").EnumerateArray(),
            predicate =>
                predicate.GetProperty("predicate_id").GetString()
                == CapabilityRegistry.DotNetOptimizedVectorInstructionRoutePresent.PredicateId
        );
    }
}

internal sealed class OptimizedCapabilityRun : IDisposable
{
    private OptimizedCapabilityRun(string directoryPath, int exitCode)
    {
        DirectoryPath = directoryPath;
        ExitCode = exitCode;
    }

    internal string DirectoryPath { get; }

    internal string EvidencePath => Path.Combine(DirectoryPath, "outputs", "capability.json");

    internal int ExitCode { get; }

    internal string ReportPath => Path.Combine(DirectoryPath, "outputs", "report.json");

    internal static OptimizedCapabilityRun InProcess(string requestJson)
    {
        string directory = PrepareDirectory(requestJson);
        int exitCode = OptimizedRunnerHost.Run([
            "capabilities",
            "--request",
            Path.Combine(directory, "request.json"),
            "--report",
            Path.Combine(directory, "outputs", "report.json"),
        ]);
        return new OptimizedCapabilityRun(directory, exitCode);
    }

    internal static OptimizedCapabilityRun BuiltProcess(string requestJson, bool disableHardwareIntrinsics)
    {
        string directory = PrepareDirectory(requestJson);
        ProcessStartInfo start = new(CanonicalExecutable())
        {
            CreateNoWindow = true,
            UseShellExecute = false,
            WorkingDirectory = directory,
        };
        start.ArgumentList.Add("capabilities");
        start.ArgumentList.Add("--request");
        start.ArgumentList.Add("request.json");
        start.ArgumentList.Add("--report");
        start.ArgumentList.Add(Path.Combine("outputs", "report.json"));
        if (disableHardwareIntrinsics)
        {
            start.Environment["DOTNET_EnableHWIntrinsic"] = "0";
        }

        using Process process = Process.Start(start)
            ?? throw new InvalidOperationException("The built dotnet_optimized runner did not start.");
        if (!process.WaitForExit(milliseconds: 30_000))
        {
            process.Kill(entireProcessTree: true);
            throw new TimeoutException("The built dotnet_optimized runner did not exit within thirty seconds.");
        }

        return new OptimizedCapabilityRun(directory, process.ExitCode);
    }

    internal byte[] ReadEvidence()
    {
        return File.ReadAllBytes(EvidencePath);
    }

    internal JsonDocument ReadReport()
    {
        return JsonDocument.Parse(File.ReadAllBytes(ReportPath));
    }

    public void Dispose()
    {
        Directory.Delete(DirectoryPath, recursive: true);
    }

    private static string PrepareDirectory(string requestJson)
    {
        string directory = OptimizedRunnerTestContext.CreateDirectory();
        File.WriteAllBytes(Path.Combine(directory, "request.json"), Encoding.UTF8.GetBytes(requestJson));
        _ = OptimizedRunnerTestContext.PrepareReport(directory);
        return directory;
    }

    internal static string CanonicalExecutable()
    {
        string frameworkDirectory = Path.TrimEndingDirectorySeparator(AppContext.BaseDirectory);
        string targetFramework = Path.GetFileName(frameworkDirectory);
        string configuration = Path.GetFileName(
            Path.GetDirectoryName(frameworkDirectory)
                ?? throw new InvalidOperationException("Test configuration directory is absent.")
        );
        string binaryRoot = Path.GetFullPath(Path.Combine(frameworkDirectory, "..", "..", ".."));
        string executableName = OperatingSystem.IsWindows()
            ? "kamerton-engine-dotnet_optimized.exe"
            : "kamerton-engine-dotnet_optimized";
        string executable = Path.Combine(
            binaryRoot,
            "Kamerton.Optimized.Runner",
            configuration,
            targetFramework,
            executableName
        );
        Assert.True(File.Exists(executable), $"Canonical dotnet_optimized runner is absent: {executable}");
        string runnerName = "Kamerton.Optimized.Runner";
        string copiedExecutable = Path.Combine(
            frameworkDirectory,
            runnerName + (OperatingSystem.IsWindows() ? ".exe" : "")
        );
        RequireSameBytes(executable, copiedExecutable);
        foreach (string suffix in new[] { ".deps.json", ".runtimeconfig.json" })
        {
            RequireSameBytes(
                Path.Combine(Path.GetDirectoryName(executable)!, runnerName + suffix),
                Path.Combine(frameworkDirectory, runnerName + suffix)
            );
        }

        foreach (string suffix in new[] { ".dll", ".pdb" })
        {
            Assert.True(
                File.Exists(Path.Combine(frameworkDirectory, runnerName + suffix)),
                $"Copied dotnet_optimized runner is missing {suffix}."
            );
        }

        // ProjectReference copies the real apphost here; its dependencies are the same
        // test-output assemblies instrumented by Coverlet, including in child processes.
        return copiedExecutable;
    }

    internal static void RequireSameBytes(string canonical, string copied)
    {
        Assert.True(File.Exists(canonical), $"Canonical dotnet_optimized runner file is absent: {canonical}");
        Assert.True(File.Exists(copied), $"Copied dotnet_optimized runner file is absent: {copied}");
        Assert.Equal(SHA256.HashData(File.ReadAllBytes(canonical)), SHA256.HashData(File.ReadAllBytes(copied)));
    }
}
