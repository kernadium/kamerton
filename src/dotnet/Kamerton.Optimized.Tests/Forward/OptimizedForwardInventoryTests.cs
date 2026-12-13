using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Optimized.Engine.State;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Optimized.Tests.Forward;

/// <summary>
/// Model-inventory classification follows full authentication without relaxing existing streaming budgets.
/// </summary>
public sealed class OptimizedForwardInventoryTests
{
    /// <summary>
    /// Canonical within-budget semantic mismatch differs from container, digest, and resource-budget refusal.
    /// </summary>
    [Theory]
    [InlineData("missing", 2, Label = "authenticated-missing-parameter")]
    [InlineData("name", 2, Label = "authenticated-wrong-name")]
    [InlineData("shape", 2, Label = "authenticated-wrong-shape")]
    [InlineData("digest", 4, Label = "wrong-name-and-stale-digest")]
    [InlineData("crc", 4, Label = "wrong-name-and-corrupt-payload")]
    [InlineData("extra-count", 2, Label = "authenticated-extra-parameter")]
    [InlineData("extra-count-crc", 4, Label = "extra-parameter-and-corrupt-payload")]
    [InlineData("extra-count-digest", 4, Label = "extra-parameter-and-stale-digest")]
    [InlineData("extra-count-trailing", 4, Label = "extra-parameter-and-trailing-byte")]
    public async Task ShouldDistinguishSemanticInventoryWhenBoundedContainerAuthenticationCompletes(
        string mutation,
        int expectedExit
    )
    {
        // Given: An exact model pack changed semantically or physically, within the existing byte budgets.
        using OptimizedForwardProcessContext context = new();
        TensorPackRecord[] records =
        [
            .. OptimizedExecutionTestContext
                .Parameters(context.Model)
                .OrderBy(pair => pair.Key, StringComparer.Ordinal)
                .Select(pair =>
                    OptimizedForwardProcessContext.Floating(
                        pair.Key,
                        pair.Value.Shape.Dimensions.ToArray(),
                        pair.Value.Values.ToArray()
                    )
                ),
        ];
        if (mutation == "missing")
        {
            records = records[..^1];
        }
        else if (mutation.StartsWith("extra-count", StringComparison.Ordinal))
        {
            records[0] = OptimizedForwardProcessContext.Floating(records[0].Name, [1], [0F]);
            records = [.. records, OptimizedForwardProcessContext.Floating("z", [1], [0F])];
            TensorPackResourceBudget budget = EngineStateResourceBudget.For(ParameterShapePlan.Create(context.Model));
            Assert.True((ulong)OptimizedForwardProcessContext.Pack(records).Length <= budget.MaximumFileByteCount);
            Assert.True((ulong)records.Sum(record => record.Payload.Length) <= budget.MaximumTotalPayloadByteCount);
            Assert.Equal(ParameterShapePlan.Create(context.Model).Count + 1, records.Length);
            Assert.True((uint)records.Length <= budget.MaximumTensorCount);
        }
        else
        {
            TensorPackRecord prior = records[0];
            records[0] = new TensorPackRecord(
                mutation == "shape" ? prior.Name : "a",
                prior.DType,
                mutation == "shape" ? [1, prior.ElementCount] : prior.Dimensions,
                prior.Payload
            );
        }

        context.WritePack("parameters", records);
        CorruptIfRequested(context, mutation);
        Dictionary<string, byte[]> before = context.InputBytes();

        // When: The actual process authenticates the bounded container before admitting its model inventory.
        int exit = await context.Run();

        // Then: Only fully authenticated, within-budget semantic mismatch is usage; no failed path publishes a
        // prediction.
        Assert.Equal(expectedExit, exit);
        RequireFailureBoundary(context, mutation, expectedExit);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        OptimizedForwardFailureTests.RequireNoOutputs(context);
    }

    /// <summary>
    /// Actual file and payload budget violations remain structural refusals independently of model inventory.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "payload-byte-budget")]
    [InlineData(true, Label = "file-byte-budget")]
    public async Task ShouldRejectPhysicalResourceOverflowWhenInventoryIsAlsoWrong(bool exceedFileBudget)
    {
        // Given: A canonical pack exceeds exactly one of the existing physical byte budgets.
        using OptimizedForwardProcessContext context = new();
        TensorPackResourceBudget budget = EngineStateResourceBudget.For(ParameterShapePlan.Create(context.Model));
        TensorPackRecord[] records = exceedFileBudget
            ?
            [
                .. Enumerable
                    .Range(
                        0,
                        checked((int)(budget.MaximumFileByteCount / TensorPackFormat.PayloadAlignmentByteCount) + 2)
                    )
                    .Select(index => OptimizedForwardProcessContext.Floating($"p{index:D8}", [1], [0F])),
            ]
            :
            [
                OptimizedForwardProcessContext.Floating(
                    "a",
                    [budget.MaximumTotalPayloadByteCount / sizeof(float) + 1],
                    new float[checked((int)(budget.MaximumTotalPayloadByteCount / sizeof(float)) + 1)]
                ),
            ];
        Assert.Equal(
            exceedFileBudget,
            (ulong)OptimizedForwardProcessContext.Pack(records).Length > budget.MaximumFileByteCount
        );
        Assert.Equal(
            !exceedFileBudget,
            (ulong)records.Sum(record => record.Payload.Length) > budget.MaximumTotalPayloadByteCount
        );
        context.WritePack("parameters", records);
        Dictionary<string, byte[]> before = context.InputBytes();

        // When: The actual executable authenticates and admits this pack.
        int exit = await context.Run();

        // Then: Physical resource violations still fail as format errors without changing or publishing state.
        Assert.Equal(4, exit);
        RequireFailureBoundary(context, "resource-budget", 4);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        OptimizedForwardFailureTests.RequireNoOutputs(context);
    }

    private static void RequireFailureBoundary(
        OptimizedForwardProcessContext context,
        string mutation,
        int expectedExit
    )
    {
        if (mutation.EndsWith("digest", StringComparison.Ordinal))
        {
            // The pinned publication plan permits a truthful report, but never a prediction or checkpoint.
            OptimizedForwardVariantTests.RequireReport(context, "io_or_format_error", 4, "invalid_artifact", null);
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
            Assert.Equal(
                "Input parameters SHA-256 does not match.",
                report.RootElement.GetProperty("error").GetProperty("message").GetString()
            );
            Assert.Equal([context.ReportPath], Directory.GetFiles(Path.Combine(context.DirectoryPath, "outputs")));
            return;
        }

        OptimizedForwardVariantTests.RequireReport(
            context,
            expectedExit == 2 ? "usage_or_configuration_error" : "io_or_format_error",
            expectedExit,
            expectedExit == 2 ? "invalid_request_or_configuration" : "invalid_forward_artifact",
            null
        );
    }

    private static void CorruptIfRequested(OptimizedForwardProcessContext context, string mutation)
    {
        JsonNode artifact = context.Request["inputs"]!
            .AsArray()
            .Single(input => input!["name"]!.GetValue<string>() == "parameters")!;
        if (mutation.EndsWith("digest", StringComparison.Ordinal))
        {
            artifact["sha256"] = new string('0', 64);
        }
        else if (mutation.EndsWith("crc", StringComparison.Ordinal))
        {
            string path = Path.Combine(context.DirectoryPath, "parameters");
            byte[] bytes = File.ReadAllBytes(path);
            bytes[^1] ^= 1;
            File.WriteAllBytes(path, bytes);
            artifact["sha256"] = TensorPackCodec.HashTensorPack(bytes);
        }
        else if (mutation.EndsWith("trailing", StringComparison.Ordinal))
        {
            string path = Path.Combine(context.DirectoryPath, "parameters");
            byte[] bytes = [.. File.ReadAllBytes(path), 0];
            Assert.True(
                (ulong)bytes.Length
                    <= EngineStateResourceBudget.For(ParameterShapePlan.Create(context.Model)).MaximumFileByteCount
            );
            File.WriteAllBytes(path, bytes);
            artifact["byte_count"] = bytes.Length.ToString(CultureInfo.InvariantCulture);
            artifact["sha256"] = TensorPackCodec.HashTensorPack(bytes);
        }
    }
}
