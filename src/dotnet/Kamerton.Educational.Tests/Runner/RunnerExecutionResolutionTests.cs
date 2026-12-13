using System;
using System.IO;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.Runner;

/// <summary>Verifies truthful requested-versus-evaluated execution reporting.</summary>
public sealed class RunnerExecutionResolutionTests
{
    /// <summary>Verifies that a known profile retains its canonical evaluated identity.</summary>
    /// <param name="existing">The valid requested field fragment.</param>
    /// <param name="replacement">The contradictory requested field fragment.</param>
    /// <param name="field">The contradictory field name.</param>
    /// <param name="requestedValue">The caller-provided value retained as requested evidence.</param>
    [Theory]
    [InlineData(
        "\"engine_id\":\"dotnet_educational\"",
        "\"engine_id\":\"unsupported\"",
        "engine_id",
        "unsupported",
        Label = "engine"
    )]
    [InlineData("\"compute_dtype\":\"fp32\"", "\"compute_dtype\":\"bf16\"", "compute_dtype", "bf16", Label = "dtype")]
    public void ShouldPublishCanonicalEvaluatedIdentityWhenKnownProfileRequestContradictsIt(
        string existing,
        string replacement,
        string field,
        string requestedValue
    )
    {
        // Given: A known profile request with one contradictory execution field
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            string request = RunnerTestContext.RequestJson.Replace(existing, replacement, StringComparison.Ordinal);
            string reportPath = RunnerTestContext.PrepareOutput(directory);

            // When: The runner evaluates the contradictory request
            int exitCode = RunnerTestContext.Run(directory, request, reportPath);

            // Then: The report preserves the request and canonical resolved identity
            Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, exitCode);
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
            Assert.Equal(
                requestedValue,
                report.RootElement.GetProperty("requested_execution").GetProperty(field).GetString()
            );
            AssertCanonicalFp32Identity(report.RootElement.GetProperty("resolved_execution"));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies fp16 declaration bytes are refused by the closed execution catalog.</summary>
    /// <param name="field">The forbidden execution-declaration field.</param>
    [Theory]
    [InlineData("master_dtype", Label = "parameter")]
    [InlineData("compute_dtype", Label = "execution")]
    [InlineData("accumulation_dtype", Label = "accumulation")]
    [InlineData("storage_dtype", Label = "activation-storage")]
    public void ShouldRejectFp16BeforeMathWhenExecutionDeclarationBytesAreInjected(string field)
    {
        // Given: Known-valid authenticated request bytes with one fp16 declaration injected
        byte[] validRequest = Encoding.UTF8.GetBytes(RunnerTestContext.RequestJson);
        byte[] injectedRequest = InjectFp16Declaration(validRequest, field);
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            string requestPath = Path.Combine(directory, "request.json");
            string reportPath = RunnerTestContext.PrepareOutput(directory);
            File.WriteAllBytes(requestPath, injectedRequest);

            // When: The actual runner admission boundary evaluates the mutated request
            int exitCode = RunnerApplication.Run(["selftest", "--request", requestPath, "--report", reportPath]);

            // Then: Catalog closure reports the exact configuration refusal before execution
            Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, exitCode);
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
            JsonElement root = report.RootElement;
            Assert.Equal(ProtocolJson.CanonicalSha256(injectedRequest), root.GetProperty("request_sha256").GetString());
            Assert.Equal("fp16", root.GetProperty("requested_execution").GetProperty(field).GetString());
            Assert.Equal("fp32", root.GetProperty("resolved_execution").GetProperty(field).GetString());
            JsonElement error = root.GetProperty("error");
            Assert.Equal(
                ProtocolConstants.Fp16NotInTrainingRecipeReasonCode,
                error.GetProperty("reason_code").GetString()
            );
            Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorStatus, root.GetProperty("status").GetString());
            Assert.False(error.TryGetProperty("reached_route", out _));
            Assert.Empty(root.GetProperty("outputs").EnumerateArray());
            Assert.Equal(JsonValueKind.Null, root.GetProperty("refusal").ValueKind);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies no report is fabricated before a configuration row is evaluated.</summary>
    [Fact]
    public void ShouldPublishNoReportWhenConfigurationProfileIsUnknown()
    {
        // Given: A request naming an unknown configuration profile
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            string request = RunnerTestContext.RequestJson.Replace(
                EducationalExecutionCatalog.Fp32DiagnosticConfigurationId,
                "unsupported",
                StringComparison.Ordinal
            );
            string reportPath = RunnerTestContext.PrepareOutput(directory);

            // When: The runner attempts to resolve the unknown profile
            int exitCode = RunnerTestContext.Run(directory, request, reportPath);

            // Then: It returns a usage error without fabricating a report
            Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, exitCode);
            Assert.False(File.Exists(reportPath));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private static void AssertCanonicalFp32Identity(JsonElement execution)
    {
        Assert.Equal("dotnet_educational", execution.GetProperty("engine_id").GetString());
        Assert.Equal("cpu_scalar", execution.GetProperty("backend_id").GetString());
        Assert.Equal(EducationalExecutionCatalog.ProviderId, execution.GetProperty("provider_id").GetString());
        Assert.Equal(
            EducationalExecutionCatalog.Fp32DiagnosticConfigurationId,
            execution.GetProperty("configuration_id").GetString()
        );
        Assert.False(execution.TryGetProperty("execution_mode", out _));
        Assert.Equal("cpu", execution.GetProperty("target_id").GetString());
        Assert.Equal("host_cpu", execution.GetProperty("device_id").GetString());
        Assert.Equal("fp32", execution.GetProperty("master_dtype").GetString());
        Assert.Equal("fp32", execution.GetProperty("compute_dtype").GetString());
        Assert.Equal("fp32", execution.GetProperty("accumulation_dtype").GetString());
        Assert.Equal("fp32", execution.GetProperty("storage_dtype").GetString());
        Assert.Equal("forbid", execution.GetProperty("materialization_permission").GetString());
    }

    private static byte[] InjectFp16Declaration(byte[] validRequest, string field)
    {
        byte[] existing = Encoding.UTF8.GetBytes($"\"{field}\":\"fp32\"");
        byte[] replacement = Encoding.UTF8.GetBytes($"\"{field}\":\"fp16\"");
        int offset = validRequest.AsSpan().IndexOf(existing);
        if (offset < 0 || validRequest.AsSpan((offset + existing.Length)..).IndexOf(existing) >= 0)
        {
            throw new InvalidOperationException("Known-valid request declaration is not unique.");
        }

        byte[] injected = (byte[])validRequest.Clone();
        replacement.CopyTo(injected.AsSpan(offset));
        return injected;
    }
}
