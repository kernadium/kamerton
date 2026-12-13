using System;
using System.IO;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.Runner;

/// <summary>Verifies admission and truthful failure of registered ordinary verbs.</summary>
public sealed class RunnerVerbValidationTests
{
    /// <summary>Verifies a registered unfinished operation is an implementation failure.</summary>
    /// <param name="verb">The ordinary verb whose implementation has not landed.</param>
    [Theory]
    [InlineData("inspect", Label = "inspect")]
    public void ShouldReturnFailedWhenOrdinaryVerbImplementationIsMissing(string verb)
    {
        // Given: A request and invocation naming an unimplemented ordinary verb
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            string request = RunnerTestContext.RequestJson.Replace(
                "\"verb\":\"selftest\"",
                $"\"verb\":\"{verb}\"",
                StringComparison.Ordinal
            );
            string requestPath = Path.Combine(directory, "request.json");
            File.WriteAllBytes(requestPath, Encoding.UTF8.GetBytes(request));

            string reportPath = RunnerTestContext.PrepareOutput(directory);

            // When: The runner reaches the registered but unfinished operation
            int exitCode = RunnerApplication.Run([verb, "--request", requestPath, "--report", reportPath]);

            // Then: It publishes report-first failure with the exact reached route
            Assert.Equal(ProtocolConstants.FailedExitCode, exitCode);
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
            JsonElement error = report.RootElement.GetProperty("error");
            Assert.Equal(
                ProtocolConstants.OperationNotImplementedReasonCode,
                error.GetProperty("reason_code").GetString()
            );
            Assert.Equal($"dotnet_educational.{verb}", error.GetProperty("reached_route").GetString());
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>
    /// Implemented numeric operations reach their closed configuration admission rather than an unfinished route.
    /// </summary>
    /// <param name="verb">The implemented ordinary operation given an empty configuration.</param>
    [Theory]
    [InlineData("apply-optimizer", Label = "apply-optimizer")]
    [InlineData("backward", Label = "backward")]
    [InlineData("backward-from-cache", Label = "backward-from-cache")]
    [InlineData("dump-activations", Label = "dump-activations")]
    [InlineData("forward", Label = "forward")]
    [InlineData("reset-neurons", Label = "reset-neurons")]
    [InlineData("train-step", Label = "train-step")]
    [InlineData("train", Label = "train")]
    public void ShouldReturnTypedUsageWhenImplementedVerbConfigurationIsMissing(string verb)
    {
        // Given: The original empty-configuration request for a now-implemented numerical operation.
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            string request = RunnerTestContext.RequestJson.Replace(
                "\"verb\":\"selftest\"",
                $"\"verb\":\"{verb}\"",
                StringComparison.Ordinal
            );
            string reportPath = RunnerTestContext.PrepareOutput(directory);

            // When: The ordinary runner reaches that operation's existing configuration admission.
            int exitCode = RunnerTestContext.Run(directory, request, reportPath, verb);

            // Then: It reports the typed usage error and no successful artifact, rather than an unimplemented route.
            Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, exitCode);
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
            Assert.Equal(
                ProtocolConstants.UsageOrConfigurationErrorStatus,
                report.RootElement.GetProperty("status").GetString()
            );
            JsonElement error = report.RootElement.GetProperty("error");
            Assert.Equal("invalid_request_or_configuration", error.GetProperty("reason_code").GetString());
            Assert.False(error.TryGetProperty("reached_route", out _));
            Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies selftest has an exact empty artifact inventory.</summary>
    /// <param name="inventory">The foreign inventory member to add.</param>
    [Theory]
    [InlineData("input", Label = "input")]
    [InlineData("output", Label = "output")]
    public void ShouldRejectRequestWhenSelftestArtifactInventoryIsNonempty(string inventory)
    {
        // Given: A selftest request carrying one forbidden artifact declaration
        string request = SelftestWithInventory(inventory);
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            string reportPath = RunnerTestContext.PrepareOutput(directory);

            // When: The selftest-specific request shape is validated
            int exitCode = RunnerTestContext.Run(directory, request, reportPath);

            // Then: The caller-owned shape error is reported as usage, not operation failure
            Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, exitCode);
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
            Assert.Contains(
                "selftest inputs and expected_outputs must be empty",
                report.RootElement.GetProperty("error").GetProperty("message").GetString(),
                StringComparison.Ordinal
            );
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private static string SelftestWithInventory(string inventory)
    {
        if (string.Equals(inventory, "input", StringComparison.Ordinal))
        {
            return RunnerTestContext.WithInput(RunnerTestContext.RequestJson, "1", RunnerTestContext.EmptySha256);
        }

        const string Output =
            "{\"name\":\"result\",\"contract_id\":\"kamerton:test_result:1.0\","
            + "\"media_type\":\"application/json\",\"path\":\"outputs/result.json\"}";
        return RunnerTestContext.RequestJson.Replace(
            "\"expected_outputs\":[]",
            $"\"expected_outputs\":[{Output}]",
            StringComparison.Ordinal
        );
    }
}

/// <summary>Verifies canonical wire scalars and lexical request surfaces.</summary>
public sealed class RunnerLexicalValidationTests
{
    /// <summary>Verifies canonical numeric admission before typed byte-count parsing.</summary>
    [Fact]
    public void ShouldReturnFormatErrorWithoutReportWhenByteCountExceedsSafeJsonDomain()
    {
        // Given: An input byte count beyond the safe JSON numeric domain
        const string Input = """
            {"name":"input","contract_id":"kamerton:test_input:1.0","media_type":"application/octet-stream","path":"input.bin","byte_count":18446744073709551616,"sha256":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"}
            """;
        string invalid = RunnerTestContext.RequestJson.Replace(
            "\"inputs\":[]",
            $"\"inputs\":[{Input}]",
            StringComparison.Ordinal
        );
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            string reportPath = RunnerTestContext.PrepareOutput(directory);

            // When: The runner canonicalizes the request before typed parsing
            int exitCode = RunnerTestContext.Run(directory, invalid, reportPath);

            // Then: It returns a format error without publishing a report
            Assert.Equal(ProtocolConstants.IoOrFormatErrorExitCode, exitCode);
            Assert.False(File.Exists(reportPath));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies that byte counts use the canonical decimal-string wire type.</summary>
    [Fact]
    public void ShouldReturnUsageErrorWhenByteCountUsesJsonNumber()
    {
        // Given: An input byte count encoded as a JSON number instead of a string
        string invalid = RunnerTestContext
            .WithInput(RunnerTestContext.RequestJson, "0", RunnerTestContext.EmptySha256)
            .Replace("\"byte_count\":\"0\"", "\"byte_count\":0", StringComparison.Ordinal);

        // When: The runner validates the byte-count wire type
        int exitCode = RunnerTestContext.RunInFreshDirectory(invalid);

        // Then: It rejects the noncanonical type as a usage error
        Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, exitCode);
    }

    /// <summary>Verifies semantic positivity after lexical zero admission.</summary>
    [Fact]
    public void ShouldRejectInputClassWhenCanonicalByteCountIsZero()
    {
        // Given: An authenticated empty input with canonical zero byte count
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            File.WriteAllBytes(Path.Combine(directory, "input.bin"), []);
            string request = RunnerTestContext.WithInput(
                RunnerTestContext.WithVerb(RunnerTestContext.RequestJson, "forward"),
                "0",
                RunnerTestContext.EmptySha256
            );
            string reportPath = RunnerTestContext.PrepareOutput(directory);

            // When: The runner applies the input artifact-class constraint
            int exitCode = RunnerTestContext.Run(directory, request, reportPath, "forward");

            // Then: It reports a usage error while retaining resolved execution identity
            Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, exitCode);
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
            Assert.Contains(
                "artifact class requires a positive byte count",
                report.RootElement.GetProperty("error").GetProperty("message").GetString(),
                StringComparison.Ordinal
            );
            JsonElement resolved = report.RootElement.GetProperty("resolved_execution");
            Assert.Equal(
                EducationalExecutionCatalog.Fp32DiagnosticConfigurationId,
                resolved.GetProperty("configuration_id").GetString()
            );
            Assert.Equal("dotnet_educational", resolved.GetProperty("engine_id").GetString());
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies rejection of noncanonical or out-of-domain decimal byte counts.</summary>
    /// <param name="byteCount">The invalid decimal string.</param>
    [Theory]
    [InlineData("", Label = "empty")]
    [InlineData("00", Label = "leading-zero")]
    [InlineData("+1", Label = "leading-plus")]
    [InlineData("01", Label = "nonzero-leading-zero")]
    [InlineData("18446744073709551616", Label = "beyond-uint64")]
    public void ShouldRejectInputWhenByteCountStringIsNoncanonical(string byteCount)
    {
        // Given: An input byte count with a noncanonical decimal-string spelling
        string invalid = RunnerTestContext.WithInput(
            RunnerTestContext.WithVerb(RunnerTestContext.RequestJson, "forward"),
            byteCount,
            RunnerTestContext.EmptySha256
        );

        // When: The runner validates the decimal-string grammar
        int exitCode = RunnerTestContext.RunInFreshDirectory(invalid, "forward");

        // Then: It rejects the byte count as a usage error
        Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, exitCode);
    }

    /// <summary>Verifies the closed ASCII grammars at the request and artifact boundary.</summary>
    /// <param name="surface">The lexical surface to invalidate.</param>
    [Theory]
    [InlineData("request_id", Label = "request-id")]
    [InlineData("input_name", Label = "input-name")]
    [InlineData("output_name", Label = "output-name")]
    [InlineData("contract_id", Label = "artifact-contract")]
    [InlineData("media_type", Label = "artifact-media-type")]
    public void ShouldRejectRequestWhenLexicalSurfaceIsNoncanonical(string surface)
    {
        // Given: A request with one noncanonical ASCII lexical surface
        string invalid = NoncanonicalLexicalRequest(surface);
        string verb = surface is "input_name" or "contract_id" or "media_type" ? "forward" : "selftest";

        // When: The runner validates the closed lexical grammar
        int exitCode = RunnerTestContext.RunInFreshDirectory(invalid, verb);

        // Then: It rejects the request as a usage error
        Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, exitCode);
    }

    private static string NoncanonicalLexicalRequest(string surface)
    {
        const string Output = """
            {"name":"result","contract_id":"kamerton:test_result:1.0","media_type":"application/json","path":"outputs/result.json"}
            """;
        string withInput = RunnerTestContext.WithInput(
            RunnerTestContext.WithVerb(RunnerTestContext.RequestJson, "forward"),
            "0",
            RunnerTestContext.EmptySha256
        );
        return surface switch
        {
            "request_id" => RunnerTestContext.RequestJson.Replace("request-1", "Request-1", StringComparison.Ordinal),
            "input_name" => withInput.Replace("\"name\":\"input\"", "\"name\":\"Input\"", StringComparison.Ordinal),
            "output_name" => RunnerTestContext.RequestJson.Replace(
                "\"expected_outputs\":[]",
                $"\"expected_outputs\":[{Output.Replace("\"result\"", "\"bad-name\"", StringComparison.Ordinal)}]",
                StringComparison.Ordinal
            ),
            "contract_id" => withInput.Replace("kamerton:test_input:1.0", "banana", StringComparison.Ordinal),
            "media_type" => withInput.Replace(
                "application/octet-stream",
                "APPLICATION/octet-stream",
                StringComparison.Ordinal
            ),
            _ => throw new ArgumentOutOfRangeException(nameof(surface)),
        };
    }
}
