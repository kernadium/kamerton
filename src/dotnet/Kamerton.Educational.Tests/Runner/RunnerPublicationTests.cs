using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.Runner;

/// <summary>Verifies the runner's trusted publication boundary.</summary>
public sealed class RunnerPublicationTests
{
    /// <summary>Verifies failure commits only its report even when results were declared.</summary>
    [Fact]
    public void ShouldPublishReportOnlyWhenValidRequestReachesUnimplementedOperation()
    {
        // Given: A valid request declaring an output the unfinished runner cannot produce
        const string Output = """
            {"name":"result","contract_id":"kamerton:test_result:1.0","media_type":"application/octet-stream","path":"outputs/result.bin"}
            """;
        string request = RunnerTestContext.WithVerb(
            RunnerTestContext.RequestJson.Replace(
                "\"expected_outputs\":[]",
                $"\"expected_outputs\":[{Output}]",
                System.StringComparison.Ordinal
            ),
            "inspect"
        );
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            string reportPath = RunnerTestContext.PrepareOutput(directory);

            // When: The runner reaches the unfinished operation
            int exitCode = RunnerTestContext.Run(directory, request, reportPath, "inspect");

            // Then: Only an empty-output failure report is published
            Assert.Equal(ProtocolConstants.FailedExitCode, exitCode);
            Assert.False(File.Exists(Path.Combine(directory, "outputs", "result.bin")));
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
            Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
            Assert.Equal(
                "operation_not_implemented",
                report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
            );
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies invalid request-path syntax is a usage error without a report.</summary>
    [Fact]
    public void ShouldReturnUsageErrorWithoutReportWhenRequestPathSyntaxIsInvalid()
    {
        // Given: A report destination paired with an invalid request-path string
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            string reportPath = RunnerTestContext.PrepareOutput(directory);

            // When: The runner parses the invalid command-line path
            int exitCode = RunnerApplication.Run(["selftest", "--request", "invalid\0path", "--report", reportPath]);

            // Then: It returns a usage error without publishing a report
            Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, exitCode);
            Assert.False(File.Exists(reportPath));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>Verifies an uncontained report path cannot receive even an error envelope.</summary>
    [Fact]
    public void ShouldPublishNoReportWhenReportPathEscapesOutputDirectory()
    {
        // Given: A report path outside the prepared output directory
        string directory = RunnerTestContext.CreateTestDirectory();
        try
        {
            RunnerTestContext.PrepareOutput(directory);
            string unsafeReportPath = Path.Combine(directory, "unsafe-report.json");

            // When: The runner validates the uncontained destination
            int exitCode = RunnerTestContext.Run(directory, RunnerTestContext.RequestJson, unsafeReportPath);

            // Then: It rejects the request without writing outside the output directory
            Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, exitCode);
            Assert.False(File.Exists(unsafeReportPath));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}
