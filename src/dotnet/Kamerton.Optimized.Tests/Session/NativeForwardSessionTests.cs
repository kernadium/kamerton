using System;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Optimized.Tests.Session;

/// <summary>Actual resident forward-cycle positioning across several native RUN admissions.</summary>
public sealed class NativeForwardSessionTests
{
    /// <summary>
    /// A persistent forward owner publishes only its actual last prediction below the declared maximum.
    /// </summary>
    [Theory]
    [InlineData(false, 1, 3, Label = "fp32-prefix-below-input-count")]
    [InlineData(true, 1, 3, Label = "bf16-prefix-below-input-count")]
    [InlineData(false, 2, 3, Label = "fp32-two-unit-prefix")]
    [InlineData(true, 2, 3, Label = "bf16-two-unit-prefix")]
    [InlineData(false, 1, int.MaxValue, Label = "fp32-maximum-allowance")]
    [InlineData(true, 1, int.MaxValue, Label = "bf16-maximum-allowance")]
    public async Task ShouldPublishActualLastPredictionWhenForwardFinishPrecedesMaximum(
        bool bfloat16,
        int completed,
        int workLimit
    )
    {
        // Given: Two authenticated operands and an allowance independent of the fixed graph/input storage.
        using OptimizedForwardProcessContext context = new(bfloat16, loss: null);
        PrepareCycle(context, workLimit);
        float[]? finalInput = completed == 1 ? null : [-0.75F, 0.125F, -0.25F, 0.5F];
        byte[] expected = bfloat16
            ? context.ExpectedOutput<BFloat16>(out _, finalInput)
            : context.ExpectedOutput<float>(out _, finalInput);
        using NativeSessionClient session = new(context.DirectoryPath, context.ReportPath, context.Request, workLimit);
        // When: The actual apphost acknowledges only completed RUNs, then closes a shorter positive prefix.
        JsonElement ready = await session.Ready();
        Assert.Equal(workLimit, ready.GetProperty("session_work_limit").GetInt32());
        for (int index = 0; index < completed; index++)
        {
            Assert.Equal(index + 1, (await session.Run(1)).GetProperty("completed_total_work").GetInt32());
            Assert.False(File.Exists(context.ReportPath));
        }
        JsonElement finished = await session.Finish();
        // Then: The terminal count is actual work, output bytes are its last operand, and no train rows appear.
        Assert.Equal(0, await session.Exit());
        Assert.Equal(completed, finished.GetProperty("completed_total_work").GetInt32());
        Assert.Equal(expected, File.ReadAllBytes(context.OutputPath("output")));
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        Assert.Single(report.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.Empty(report.RootElement.GetProperty("provenance").GetProperty("train_steps").EnumerateArray());
        Assert.Empty(report.RootElement.GetProperty("provenance").GetProperty("snapshots").EnumerateArray());
    }

    /// <summary>Splitting RUN never restarts the authenticated input cycle at its first operand.</summary>
    [Fact]
    public async Task ShouldPreserveCyclePositionWhenWorkCrossesRunBoundaries()
    {
        // Given: two distinct BF16 input operands and a three-forward authenticated ordinary request.
        using OptimizedForwardProcessContext whole = new(bfloat16: true, loss: null);
        using OptimizedForwardProcessContext split = new(bfloat16: true, loss: null);
        PrepareCycle(whole);
        PrepareCycle(split);
        using NativeSessionClient session = new(split.DirectoryPath, split.ReportPath, split.Request, 3);
        // When: the second RUN begins at the second operand rather than resetting the cycle.
        _ = await session.Ready();
        _ = await session.Run(1);
        _ = await session.Empty();
        Assert.Equal(3, (await session.Run(2)).GetProperty("completed_total_work").GetInt32());
        _ = await session.Finish();
        Assert.Equal(0, await session.Exit());
        Assert.Equal(0, await whole.Run());
        // Then: ordinary final output bytes agree and no training/cache artifacts are invented.
        Assert.Equal(File.ReadAllBytes(whole.OutputPath("output")), File.ReadAllBytes(split.OutputPath("output")));
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(split.ReportPath));
        Assert.Single(report.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.Empty(report.RootElement.GetProperty("provenance").GetProperty("train_steps").EnumerateArray());
        Assert.Empty(report.RootElement.GetProperty("provenance").GetProperty("snapshots").EnumerateArray());
    }

    internal static void PrepareCycle(OptimizedForwardProcessContext context, int workLimit = 3)
    {
        JsonArray inputs = context.Request["inputs"]!.AsArray();
        JsonNode first = inputs.Single(input => input!["name"]!.GetValue<string>() == "input")!;
        first["name"] = "step_00000000_input";
        context.WritePack(
            "second-input",
            [OptimizedForwardProcessContext.Floating("input", [2, 2], [-0.75F, 0.125F, -0.25F, 0.5F])]
        );
        inputs.Single(input => input!["name"]!.GetValue<string>() == "second-input")!["name"] = "step_00000001_input";
        context.WriteArtifact(
            ForwardSequenceContract.ControlRole,
            SessionSourceFixture.Canonical(
                new { schema = ForwardSequenceContract.ControlSchema, forward_count = workLimit }
            ),
            ProtocolConstants.ContractId,
            "application/json"
        );
    }
}

/// <summary>Measures caller allocations without concurrent test collections.</summary>
[Collection(nameof(SerialAllocationMeasurements))]
[Trait("Category", "Allocation")]
public sealed class NativeForwardSessionAllocationTests
{
    /// <summary>Fixed-shape preparation and one-shot publication stay independent of the session allowance.</summary>
    [Fact]
    public void ShouldKeepPreparedStorageAndExactPublishWhenForwardAllowanceIsMaximum()
    {
        // Given: Identical actual graph/input storage under the small and largest permitted maxima.
        int[] limits = [3, int.MaxValue];

        // When: Each allowance prepares a native session, and its once-only publication is exercised.
        long[] allocated = Array.ConvertAll(limits, PrepareAndPublishOnce);

        // Then: The largest allowance does not cause max-proportional managed allocation on the preparation caller.
        Assert.True(
            allocated[1] <= allocated[0] + 64 * 1024,
            $"Caller preparation bytes: small={allocated[0]}, maximum={allocated[1]}."
        );
    }

    private static long PrepareAndPublishOnce(int limit)
    {
        using OptimizedForwardProcessContext context = new(loss: null);
        NativeForwardSessionTests.PrepareCycle(context, limit);
        byte[] bytes = SessionSourceFixture.Canonical(context.Request);
        string path = Path.Combine(context.DirectoryPath, "request.json");
        File.WriteAllBytes(path, bytes);
        EngineRequest request = ProtocolJson.DeserializeRequest(bytes);
        ArtifactPath.AuthenticateInputs(path, request);
        OptimizedRunnerDispatchRequest dispatch = new(
            new RunnerInvocation("forward", path, context.ReportPath),
            request,
            ProtocolJson.CanonicalSha256(bytes),
            ArtifactPath.ResolveOutputPlan(path, context.ReportPath, request),
            context.Execution
        );
        // Caller-thread allocation is measured only around native prepared-owner admission, without a RUN.
        long before = GC.GetAllocatedBytesForCurrentThread();
        using IOrdinarySessionOperation operation = OptimizedForwardOperation.PrepareSession(dispatch, limit).Operation;
        long allocatedBytes = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.Equal(limit, operation.WorkLimit);
        Assert.Throws<ArgumentException>(operation.Finish);
        operation.Run(1);
        OptimizedPreparedForwardSession<float> prepared = Assert.IsType<OptimizedPreparedForwardSession<float>>(
            operation
        );
        Assert.Throws<ArgumentException>(() => prepared.Publish());
        Assert.False(File.Exists(context.ReportPath));
        _ = operation.Finish();
        // Session publication is once-only; default one-shot publication never accepted the partial prefix.
        Assert.Throws<ArgumentException>(operation.Finish);
        Assert.Throws<ArgumentException>(() => operation.Run(1));
        Assert.Equal(context.ExpectedOutput<float>(out _), File.ReadAllBytes(context.OutputPath("output")));

        return allocatedBytes;
    }
}
