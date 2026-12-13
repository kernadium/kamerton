using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Xunit;

namespace Kamerton.Optimized.Tests.Forward;

/// <summary>
/// Actual executable/native composition checks, not independent numerical or tolerance certification.
/// </summary>
public sealed class OptimizedForwardOperationTests
{
    /// <summary>Ordinary source artifacts drive exact native output storage and optional stored FP32 loss.</summary>
    [Theory]
    [InlineData(false, null, false, Label = "fp32-prediction")]
    [InlineData(true, null, false, Label = "bf16-prediction")]
    [InlineData(false, "mean_squared_error", false, Label = "fp32-mse")]
    [InlineData(true, "mean_squared_error", false, Label = "bf16-mse")]
    [InlineData(false, "softmax_cross_entropy", false, Label = "fp32-ce")]
    [InlineData(true, "softmax_cross_entropy", false, Label = "bf16-ce")]
    [InlineData(false, "mean_squared_error", true, Label = "fp32-optimizer-config-without-state")]
    [InlineData(true, "mean_squared_error", true, Label = "bf16-optimizer-config-without-state")]
    public async Task ShouldMatchNativeStorageWhenRealForwardReadsAuthenticatedSources(
        bool bfloat16,
        string? lossIdentity,
        bool optimizer
    )
    {
        // Given: Independent process and direct-host requests over identical non-golden native fixture inputs.
        using OptimizedForwardProcessContext process = new(bfloat16, lossIdentity, optimizer);
        using OptimizedForwardProcessContext direct = new(bfloat16, lossIdentity, optimizer);
        Dictionary<string, byte[]> inputs = process.InputBytes();
        byte[] expected = bfloat16
            ? process.ExpectedOutput<BFloat16>(out float? loss)
            : process.ExpectedOutput<float>(out loss);

        // When: The built dotnet_optimized apphost and supported direct host execute the same ordinary request.
        Assert.Equal(0, await process.Run());
        Assert.Equal(0, await direct.Run(direct: true));

        // Then: Exact result bytes, scalar-loss bits and complete report identities agree with the native product
        // route.
        Assert.Equal(expected, File.ReadAllBytes(process.OutputPath("output")));
        Assert.Equal(expected, File.ReadAllBytes(direct.OutputPath("output")));
        Assert.Equal(File.ReadAllBytes(direct.ReportPath), File.ReadAllBytes(process.ReportPath));
        if (loss is not null)
        {
            Assert.Equal(
                OptimizedForwardProcessContext.Pack([
                    OptimizedForwardProcessContext.Floating("loss", [], [loss.Value]),
                ]),
                File.ReadAllBytes(process.OutputPath("loss"))
            );
        }

        Assert.Equal(loss is not null, File.Exists(process.OutputPath("loss")));
        RequireInputsUnchanged(inputs);
        RequireReport(process, loss is null ? 1 : 2);
    }

    /// <summary>
    /// The exact registered SIMD route refuses when the actual child runtime disables hardware intrinsics.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public async Task ShouldPublishTypedRefusalWhenActualRuntimeCannotExecuteSimd(bool bfloat16)
    {
        // Given: A valid request on a child process with the product's SIMD mechanism disabled.
        using OptimizedForwardProcessContext context = new(bfloat16);

        // When: The real graph route reaches its native SIMD guard.
        int exit = await context.Run(disableHardwareIntrinsics: true);

        // Then: Exit five retains the exact registered false predicate, never a substituted scalar success.
        Assert.Equal(5, exit);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        Assert.Equal(
            CapabilityRegistry.DotNetOptimizedVectorInstructionRoutePresent.PredicateId,
            report.RootElement.GetProperty("refusal").GetProperty("capability_predicate_id").GetString()
        );
        Assert.False(report.RootElement.GetProperty("refusal").GetProperty("predicate_value").GetBoolean());
        OptimizedForwardFailureTests.RequireNoOutputs(context);
    }

    internal static void RequireInputsUnchanged(Dictionary<string, byte[]> inputs)
    {
        foreach ((string path, byte[] bytes) in inputs)
        {
            Assert.Equal(bytes, File.ReadAllBytes(path));
        }
    }

    private static void RequireReport(OptimizedForwardProcessContext context, int count)
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        JsonElement report = document.RootElement;
        Assert.Equal("success", report.GetProperty("status").GetString());
        Assert.Equal(
            ProtocolJson.CanonicalSha256(File.ReadAllBytes(Path.Combine(context.DirectoryPath, "request.json"))),
            report.GetProperty("request_sha256").GetString()
        );
        Assert.Equal(context.Execution, report.GetProperty("resolved_execution").Deserialize<ExecutionConfiguration>());
        Assert.Equal(count, report.GetProperty("outputs").GetArrayLength());
        foreach (JsonElement output in report.GetProperty("outputs").EnumerateArray())
        {
            byte[] bytes = File.ReadAllBytes(context.OutputPath(output.GetProperty("name").GetString()!));
            Assert.Equal(
                bytes.Length.ToString(CultureInfo.InvariantCulture),
                output.GetProperty("byte_count").GetString()
            );
            Assert.Equal(
                Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(bytes)),
                output.GetProperty("sha256").GetString()
            );
        }

        JsonElement provenance = report.GetProperty("provenance");
        Assert.Equal(5, provenance.EnumerateObject().Count());
        Assert.Empty(provenance.GetProperty("snapshots").EnumerateArray());
        Assert.Empty(provenance.GetProperty("train_steps").EnumerateArray());
        Assert.Equal(JsonValueKind.Null, provenance.GetProperty("selftest").ValueKind);
        Assert.Equal(JsonValueKind.Null, provenance.GetProperty("update_evidence").ValueKind);
        Assert.Equal(JsonValueKind.Null, provenance.GetProperty("source_state_configuration_sha256").ValueKind);
        Assert.False(File.Exists(context.OutputPath("activation_cache")));
    }
}
