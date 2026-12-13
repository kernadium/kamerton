using System;
using System.IO;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner;
using Xunit;

namespace Kamerton.Optimized.Tests.Capability;

/// <summary>Verifies dotnet_optimized rejects FP16 recipe declarations before dispatch or numerical work.</summary>
public sealed class OptimizedFp16RecipeRefusalTests
{
    /// <summary>Proves the recognized FP16 token yields the same fixed configuration reason.</summary>
    /// <param name="field">One forbidden recipe declaration.</param>
    [Theory]
    [InlineData("master_dtype", Label = "parameter")]
    [InlineData("compute_dtype", Label = "execution")]
    [InlineData("accumulation_dtype", Label = "accumulation")]
    [InlineData("storage_dtype", Label = "activation-storage")]
    public void ShouldRefuseBeforeMathWhenFp16RecipeDeclarationIsRequested(string field)
    {
        // Given: A valid dotnet_optimized request with one recognized but forbidden FP16 declaration.
        string directory = OptimizedRunnerTestContext.CreateDirectory();
        try
        {
            string requestPath = Path.Combine(directory, "request.json");
            string reportPath = OptimizedRunnerTestContext.PrepareReport(directory);
            string request = OptimizedRunnerTestContext.RequestJson.Replace(
                $"\"{field}\":\"fp32\"",
                $"\"{field}\":\"fp16\"",
                StringComparison.Ordinal
            );
            File.WriteAllText(requestPath, request);

            // When: The real host evaluates the declaration before numerical dispatch.
            int exit = OptimizedRunnerHost.Run(["selftest", "--request", requestPath, "--report", reportPath]);

            // Then: The usage error names the recipe, never a fabricated false hardware predicate.
            Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorExitCode, exit);
            using JsonDocument json = JsonDocument.Parse(File.ReadAllBytes(reportPath));
            JsonElement report = json.RootElement;
            Assert.Equal(ProtocolConstants.UsageOrConfigurationErrorStatus, report.GetProperty("status").GetString());
            Assert.Equal(
                ProtocolConstants.Fp16NotInTrainingRecipeReasonCode,
                report.GetProperty("error").GetProperty("reason_code").GetString()
            );
            Assert.False(report.GetProperty("error").TryGetProperty("reached_route", out _));
            Assert.Equal(JsonValueKind.Null, report.GetProperty("refusal").ValueKind);
            Assert.Empty(report.GetProperty("outputs").EnumerateArray());
            Assert.Equal("fp16", report.GetProperty("requested_execution").GetProperty(field).GetString());
            Assert.Equal("fp32", report.GetProperty("resolved_execution").GetProperty(field).GetString());
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
}
