using System;
using System.IO;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner.Capability;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Tests.Runner;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.RunnerSupport.Capability;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.Educational.Tests.Capability;

internal static class CapabilityQueryTestContext
{
    internal const string EvidenceRelativePath = "outputs/capability.json";

    internal const string RequestJson = """
        {"contract_id":"kamerton:engine_protocol:1.0","request_id":"capability-request-1","verb":"capabilities","output_directory":"outputs","requested_execution":{"engine_id":"dotnet_educational","backend_id":"cpu_scalar","provider_id":"project_owned_scalar","configuration_id":"dotnet_educational_cpu_scalar_fp32","target_id":"cpu","device_id":"host_cpu","master_dtype":"fp32","compute_dtype":"fp32","accumulation_dtype":"fp32","storage_dtype":"fp32","materialization_permission":"forbid"},"allow_substitution":false,"configuration":{},"inputs":[],"expected_outputs":[{"name":"capability_evidence","contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","path":"outputs/capability.json"}]}
        """;

    internal static void VerifyDeviceKey(JsonElement actual, JsonElement expected)
    {
        Assert.Equal(expected.GetProperty("engine_id").GetString(), actual.GetProperty("engine_id").GetString());
        Assert.Equal(expected.GetProperty("backend_id").GetString(), actual.GetProperty("backend_id").GetString());
        Assert.Equal(expected.GetProperty("provider_id").GetString(), actual.GetProperty("provider_id").GetString());
        Assert.Equal(expected.GetProperty("device_id").GetString(), actual.GetProperty("device_id").GetString());
        Assert.True(
            JsonElement.DeepEquals(expected.GetProperty("target_identity"), actual.GetProperty("target_identity"))
        );
    }

    internal static CapabilityQueryRun Run(string request)
    {
        string directory = RunnerTestContext.CreateTestDirectory();
        string reportPath = RunnerTestContext.PrepareOutput(directory);
        int exitCode = RunnerTestContext.Run(directory, request, reportPath, "capabilities");
        return new CapabilityQueryRun(directory, reportPath, Path.Combine(directory, EvidenceRelativePath), exitCode);
    }

    internal static CapabilityQueryRun RunPrepared(
        DeclaredSelftestRoster roster,
        Func<ExecutionConfiguration, bool>? observeResident = null
    )
    {
        string directory = RunnerTestContext.CreateTestDirectory();
        string reportPath = RunnerTestContext.PrepareOutput(directory);
        string requestPath = Path.Combine(directory, "request.json");
        byte[] bytes = Encoding.UTF8.GetBytes(RequestJson);
        File.WriteAllBytes(requestPath, bytes);
        EngineRequest request = ProtocolJson.DeserializeRequest(bytes);
        CapabilityQueryMechanics.ValidateRequest(request);
        ArtifactPublicationPlan plan = ArtifactPath.ResolveOutputPlan(requestPath, reportPath, request);
        int exitCode = CapabilityQueryOperation.ExecutePrepared(
            request,
            ProtocolJson.CanonicalSha256(bytes),
            ExecutionConfigurationMapper.FromProtocol(request.RequestedExecution),
            new RunnerInvocation("capabilities", requestPath, reportPath),
            plan,
            roster,
            observeResident
        );
        return new CapabilityQueryRun(directory, reportPath, Path.Combine(directory, EvidenceRelativePath), exitCode);
    }
}

internal sealed class CapabilityQueryRun : IDisposable
{
    internal CapabilityQueryRun(string directory, string reportPath, string evidencePath, int exitCode)
    {
        Directory = directory;
        ReportPath = reportPath;
        EvidencePath = evidencePath;
        ExitCode = exitCode;
    }

    internal string Directory { get; }

    internal string EvidencePath { get; }

    internal int ExitCode { get; }

    internal string ReportPath { get; }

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
        System.IO.Directory.Delete(Directory, recursive: true);
    }
}
