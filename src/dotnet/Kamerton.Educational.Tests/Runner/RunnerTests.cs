using System;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Operation;
using Kamerton.RunnerSupport.Admission;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.Runner;

/// <summary>Verifies runner argument parsing, validation, and report publication.</summary>
public sealed class RunnerTests
{
    /// <summary>Verifies parsing of the ordinary self-test invocation.</summary>
    [Fact]
    public void ShouldParseInvocationWhenArgumentsAreExactAndOrdinary()
    {
        // Given: An exact ordinary selftest argument sequence
        string[] arguments = ["selftest", "--request", "request.json", "--report", "report.json"];

        // When: The runner invocation parser reads the arguments
        RunnerInvocation invocation = RunnerInvocation.Parse(arguments, OperationRouteRegistry.Verbs);

        // Then: The verb and request/report paths are preserved exactly
        Assert.Equal("selftest", invocation.Verb);
        Assert.Equal("request.json", invocation.RequestPath);
        Assert.Equal("report.json", invocation.ReportPath);
    }

    /// <summary>Verifies the reset operation is an ordinary protocol verb.</summary>
    [Fact]
    public void ShouldParseInvocationWhenResetNeuronsVerbIsUsed()
    {
        // Given: An exact reset-neurons argument sequence
        string[] arguments = ["reset-neurons", "--request", "request.json", "--report", "report.json"];

        // When: The runner invocation parser validates the reset verb
        RunnerInvocation invocation = RunnerInvocation.Parse(arguments, OperationRouteRegistry.Verbs);

        // Then: Parsing preserves the reset-neurons operation identity
        Assert.Equal("reset-neurons", invocation.Verb);
    }

    /// <summary>Verifies rejection of a nonordinary protocol verb.</summary>
    /// <param name="verb">The unsupported verb under test.</param>
    [Theory]
    [InlineData("matrix_multiplication", Label = "matrix-multiplication")]
    [InlineData("batch", Label = "batch")]
    [InlineData("unknown", Label = "unknown")]
    [InlineData("benchmark", Label = "unsupported-benchmark")]
    public void ShouldRejectProtocolVerbWhenVerbIsNonordinary(string verb)
    {
        // Given: An argument sequence containing a nonordinary protocol verb
        string[] arguments = [verb, "--request", "request.json", "--report", "report.json"];

        // When: The runner invocation parser validates the verb
        void Act()
        {
            RunnerInvocation.Parse(arguments, OperationRouteRegistry.Verbs);
        }

        // Then: Parsing rejects the unsupported verb
        Assert.Throws<ArgumentException>(Act);
    }

    /// <summary>Verifies report-first failure for a valid request reaching unfinished code.</summary>
    [Fact]
    public void ShouldPublishOperationNotImplementedFailureWhenSelftestIsNotReady()
    {
        // Given: A valid selftest request whose operation route is unfinished
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            string requestPath = Path.Combine(directory, "request.json");
            string reportPath = RunnerTestContext.PrepareOutput(directory);
            byte[] requestBytes = Encoding.UTF8.GetBytes(RunnerTestContext.RequestJson);
            File.WriteAllBytes(requestPath, requestBytes);

            // When: The runner processes the selftest invocation
            int exitCode = RunnerApplication.Run(["selftest", "--request", requestPath, "--report", reportPath]);

            // Then: It publishes an authenticated report-first failure
            Assert.Equal(ProtocolConstants.FailedExitCode, exitCode);
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
            JsonElement root = report.RootElement;
            Assert.Equal(ProtocolConstants.FailedStatus, root.GetProperty("status").GetString());
            Assert.Equal(JsonValueKind.Null, root.GetProperty("refusal").ValueKind);
            Assert.Equal(
                ProtocolConstants.OperationNotImplementedReasonCode,
                root.GetProperty("error").GetProperty("reason_code").GetString()
            );
            Assert.Equal(
                "dotnet_educational.selftest",
                root.GetProperty("error").GetProperty("reached_route").GetString()
            );
            Assert.Equal(ProtocolJson.CanonicalSha256(requestBytes), root.GetProperty("request_sha256").GetString());
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies create-once preservation on a repeated invocation.</summary>
    [Fact]
    public void ShouldPreserveCreateOnceReportWhenInvocationIsRepeated()
    {
        // Given: A create-once report produced by an initial invocation
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            string requestPath = Path.Combine(directory, "request.json");
            string reportPath = RunnerTestContext.PrepareOutput(directory);
            File.WriteAllBytes(requestPath, Encoding.UTF8.GetBytes(RunnerTestContext.RequestJson));
            string[] arguments = ["selftest", "--request", requestPath, "--report", reportPath];
            int firstExit = RunnerApplication.Run(arguments);
            byte[] firstReport = File.ReadAllBytes(reportPath);

            // When: The identical invocation attempts to publish again
            int secondExit = RunnerApplication.Run(arguments);

            // Then: The second run fails and preserves the first report bytes
            Assert.Equal(ProtocolConstants.FailedExitCode, firstExit);
            Assert.Equal(ProtocolConstants.IoOrFormatErrorExitCode, secondExit);
            Assert.Equal(firstReport, File.ReadAllBytes(reportPath));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}

/// <summary>Verifies request validation and exit-code classification.</summary>
public sealed class RunnerValidationTests
{
    /// <summary>Verifies exit 2 for content outside the closed request contract.</summary>
    /// <param name="existing">The exact valid request fragment to replace.</param>
    /// <param name="replacement">The invalid request fragment.</param>
    [Theory]
    [InlineData("\"expected_outputs\":[]", "\"expected_outputs\":[],\"unknown\":true", Label = "unknown-request-field")]
    [InlineData("\"configuration\":{}", "\"configuration\":{\"unknown\":true}", Label = "unknown-configuration-field")]
    [InlineData("\"inputs\":[]", "\"inputs\":[null]", Label = "null-input")]
    [InlineData("\"expected_outputs\":[]", "\"expected_outputs\":[null]", Label = "null-expected-output")]
    [InlineData("\"allow_substitution\":false", "\"allow_substitution\":true", Label = "strict-substitution")]
    public void ShouldRejectRequestWhenContentViolatesClosedContract(string existing, string replacement)
    {
        // Given: A request containing one closed-contract violation
        string invalid = RunnerTestContext.RequestJson.Replace(existing, replacement, StringComparison.Ordinal);

        // When: The runner validates the request content
        int exitCode = RunnerTestContext.RunInFreshDirectory(invalid);

        // Then: It classifies the violation as a usage error
        Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, exitCode);
    }

    /// <summary>Verifies exit 4 for syntactically malformed JSON.</summary>
    [Fact]
    public void ShouldClassifyJsonAsFormatErrorWhenSyntaxIsMalformed()
    {
        // Given: A request with truncated JSON syntax
        string invalid = RunnerTestContext.RequestJson[..^1];

        // When: The runner parses the malformed request
        int exitCode = RunnerTestContext.RunInFreshDirectory(invalid);

        // Then: It classifies malformed JSON as a format error
        Assert.Equal(ProtocolConstants.IoOrFormatErrorExitCode, exitCode);
    }

    /// <summary>Verifies extraction preserves format classification for an empty request.</summary>
    [Fact]
    public void ShouldClassifyRequestAsFormatErrorWhenFileIsEmpty()
    {
        // Given: An empty request whose canonical byte identity cannot be formed.
        const string Invalid = "";

        // When: The shared request mechanics are reached through the dotnet_educational host.
        int exitCode = RunnerTestContext.RunInFreshDirectory(Invalid);

        // Then: Hashing rejects the empty JSON before the typed parse-input boundary.
        Assert.Equal(ProtocolConstants.IoOrFormatErrorExitCode, exitCode);
    }

    /// <summary>Verifies exit 4 before report construction for an unsafe JSON integer.</summary>
    [Fact]
    public void ShouldClassifyIntegerAsFormatErrorWhenValueIsUnsafe()
    {
        // Given: A request containing an unsafe integral JSON value
        string invalid = RunnerTestContext.RequestJson.Replace(
            "\"configuration\":{}",
            "\"configuration\":{\"unsafe\":999999999999999999999999999999}",
            StringComparison.Ordinal
        );

        // When: The runner canonicalizes the request before reporting
        int exitCode = RunnerTestContext.RunInFreshDirectory(invalid);

        // Then: It classifies the unsafe integer as a format error
        Assert.Equal(ProtocolConstants.IoOrFormatErrorExitCode, exitCode);
    }

    /// <summary>Verifies rejection before allocating an oversized request payload.</summary>
    [Fact]
    public void ShouldClassifyRequestAsFormatErrorWhenResourceBudgetIsExceeded()
    {
        // Given: A request file one byte beyond the resource budget
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            string requestPath = Path.Combine(directory, "request.json");
            using (FileStream request = File.Create(requestPath))
            {
                request.SetLength(RunnerApplication.MaximumRequestByteCount + 1L);
            }

            // When: The runner admits the oversized request file
            int exitCode = RunnerApplication.Run([
                "selftest",
                "--request",
                requestPath,
                "--report",
                RunnerTestContext.PrepareOutput(directory),
            ]);

            // Then: It returns a format error without admitting the oversized file
            Assert.Equal(ProtocolConstants.IoOrFormatErrorExitCode, exitCode);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies containment of expected outputs in the output directory.</summary>
    [Fact]
    public void ShouldRejectExpectedOutputWhenPathIsOutsideOutputDirectory()
    {
        // Given: A request declaring an expected output outside its output directory
        const string Output = """
            {"name":"result","contract_id":"kamerton:test_result:1.0","media_type":"application/json","path":"outside.json"}
            """;
        string invalid = RunnerTestContext.RequestJson.Replace(
            "\"expected_outputs\":[]",
            $"\"expected_outputs\":[{Output}]",
            StringComparison.Ordinal
        );

        // When: The runner validates expected-output containment
        int exitCode = RunnerTestContext.RunInFreshDirectory(invalid);

        // Then: It rejects the uncontained path as a usage error
        Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, exitCode);
    }

    /// <summary>Verifies I/O classification of absent or unauthenticated inputs.</summary>
    /// <param name="createInput">Whether to create an input with the wrong digest.</param>
    [Theory]
    [InlineData(false, Label = "missing")]
    [InlineData(true, Label = "digest-mismatch")]
    public void ShouldClassifyInputAsIoErrorWhenInputIsMissingOrDigestMismatched(bool createInput)
    {
        // Given: A declared input that is absent or has mismatched bytes
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            if (createInput)
            {
                File.WriteAllBytes(Path.Combine(directory, "input.bin"), [0x2A]);
            }

            string invalid = RunnerTestContext.WithInput(
                RunnerTestContext.WithVerb(RunnerTestContext.RequestJson, "forward"),
                "1",
                RunnerTestContext.EmptySha256
            );

            // When: The runner authenticates the declared input
            int exitCode = RunnerTestContext.Run(
                directory,
                invalid,
                RunnerTestContext.PrepareOutput(directory),
                "forward"
            );

            // Then: It classifies failed input authentication as an I/O error
            Assert.Equal(ProtocolConstants.IoOrFormatErrorExitCode, exitCode);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies operation failure only after authenticating declared inputs.</summary>
    [Fact]
    public void ShouldReturnFailedWhenDeclaredInputIsAuthenticated()
    {
        // Given: A declared input with matching byte count and digest
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            byte[] input = [0x2A];
            File.WriteAllBytes(Path.Combine(directory, "input.bin"), input);
            string request = RunnerTestContext.WithInput(
                RunnerTestContext.WithVerb(RunnerTestContext.RequestJson, "inspect"),
                input.Length.ToString(System.Globalization.CultureInfo.InvariantCulture),
                Convert.ToHexStringLower(SHA256.HashData(input))
            );

            // When: The runner authenticates and evaluates the request
            int exitCode = RunnerTestContext.Run(
                directory,
                request,
                RunnerTestContext.PrepareOutput(directory),
                "inspect"
            );

            // Then: It reaches the operation route and returns its report-first failure
            Assert.Equal(ProtocolConstants.FailedExitCode, exitCode);
            Assert.Equal(input, File.ReadAllBytes(Path.Combine(directory, "input.bin")));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}

internal static class RunnerTestContext
{
    internal const string EmptySha256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

    internal const string RequestJson = """
        {"contract_id":"kamerton:engine_protocol:1.0","request_id":"request-1","verb":"selftest","output_directory":"outputs","requested_execution":{"engine_id":"dotnet_educational","backend_id":"cpu_scalar","provider_id":"project_owned_scalar","configuration_id":"dotnet_educational_cpu_scalar_fp32","target_id":"cpu","device_id":"host_cpu","master_dtype":"fp32","compute_dtype":"fp32","accumulation_dtype":"fp32","storage_dtype":"fp32","materialization_permission":"forbid"},"allow_substitution":false,"configuration":{},"inputs":[],"expected_outputs":[]}
        """;

    internal static int RunInFreshDirectory(string request)
    {
        return RunInFreshDirectory(request, "selftest");
    }

    internal static int RunInFreshDirectory(string request, string verb)
    {
        string directory = CreateTestDirectory();
        try
        {
            return Run(directory, request, PrepareOutput(directory), verb);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    internal static string WithInput(string request, string byteCount, string sha256)
    {
        string input =
            $"{{\"name\":\"input\",\"contract_id\":\"kamerton:test_input:1.0\","
            + $"\"media_type\":\"application/octet-stream\",\"path\":\"input.bin\","
            + $"\"byte_count\":\"{byteCount}\",\"sha256\":\"{sha256}\"}}";
        return request.Replace("\"inputs\":[]", $"\"inputs\":[{input}]", StringComparison.Ordinal);
    }

    internal static string WithVerb(string request, string verb)
    {
        return request.Replace("\"verb\":\"selftest\"", $"\"verb\":\"{verb}\"", StringComparison.Ordinal);
    }

    internal static int Run(string directory, string request)
    {
        return Run(directory, request, PrepareOutput(directory));
    }

    internal static int Run(string directory, string request, string reportPath)
    {
        return Run(directory, request, reportPath, "selftest");
    }

    internal static int Run(string directory, string request, string reportPath, string verb)
    {
        string requestPath = Path.Combine(directory, "request.json");
        File.WriteAllBytes(requestPath, Encoding.UTF8.GetBytes(request));
        return RunnerApplication.Run([verb, "--request", requestPath, "--report", reportPath]);
    }

    internal static string PrepareOutput(string directory)
    {
        string output = Path.Combine(directory, "outputs");
        Directory.CreateDirectory(output);
        return Path.Combine(output, "report.json");
    }

    internal static string CreateTestDirectory()
    {
        return TestDirectories.Create("kamerton-runner");
    }
}
