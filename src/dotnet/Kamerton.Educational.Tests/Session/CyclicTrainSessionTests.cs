using System;
using System.IO;
using System.Linq;
using System.Runtime.ExceptionServices;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Train;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Runner;
using Kamerton.Educational.Tests.Train;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Session;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.Session;

/// <summary>End-to-end cyclic educational train sessions, numerical parity, continuation and refusals.</summary>
public sealed class CyclicTrainSessionTests : CyclicTrainPrecedenceSuite
{
    /// <summary>
    /// Multi-RUN cyclic wrap-around matches unrolled ordinary train bit-for-bit and publishes one final step witness.
    /// </summary>
    /// <param name="bfloat16">Whether parameters use BF16 storage rather than FP32.</param>
    [Theory]
    [InlineData(false, Label = "fp32-cyclic-wrap-around")]
    [InlineData(true, Label = "bf16-cyclic-wrap-around")]
    public async Task ShouldMatchUnrolledOrdinaryTrainWhenCyclicSessionWrapsAround(bool bfloat16)
    {
        // Given: Identical initial state with K=3 distinct pairs (L=int.MaxValue) versus an unrolled 7-step train.
        using ApplyOptimizerTestContext source = new(bfloat16: bfloat16);
        using TrainOperationTestContext unrolled = CyclicTrainSessionFixture.CreateUnrolled(source, 7);
        using TrainOperationTestContext cyclic = CyclicTrainSessionFixture.CreateCyclic(source, int.MaxValue);
        using IOrdinarySessionOperation operation = CyclicTrainSessionFixture.AdmitPreparedTrain(cyclic, int.MaxValue);

        // When: Three incremental RUN batches complete 2 + 3 + 2 = 7 steps and finish early below L.
        Assert.Equal(int.MaxValue, operation.WorkLimit);
        Assert.Equal(OrdinarySessionCompletionPolicy.PositivePrefixWithinLimit, operation.CompletionPolicy);
        ArgumentException zeroFinish = Assert.Throws<ArgumentException>(operation.Finish);
        Assert.Contains("positive completed steps once", zeroFinish.Message, StringComparison.Ordinal);
        operation.Run(2);
        Assert.False(File.Exists(cyclic.Context.ReportPath));
        operation.Run(3);
        operation.Run(2);
        _ = operation.Finish();
        BackwardCacheTestContext.RequireSuccess(unrolled.Context, await unrolled.Run());

        // Then: State files match bit-for-bit, provenance records only step 00000000, and continuation works.
        TrainOperationTests.RequireStateEquality(unrolled.Context, cyclic.Context);
        CyclicTrainSessionAssertions.AssertReportFilesMatchFinalUnrolledStep(
            unrolled.Context.ReportPath,
            cyclic.Context.ReportPath,
            "7",
            "00000000"
        );

        using TrainOperationTestContext continuation = new(source, 1);
        continuation.ContinueFrom(cyclic.Context);
        BackwardCacheTestContext.RequireSuccess(continuation.Context, await continuation.Run());
        using JsonDocument resumed = JsonDocument.Parse(File.ReadAllBytes(continuation.Context.ReportPath));
        _ = TrainOperationTests.RequireTrainReport(resumed.RootElement, "7", "8", 1);
    }

    /// <summary>
    /// Single-step cyclic finish binds incoming generation directly to before.parameter_generation_id.
    /// </summary>
    [Fact]
    public async Task ShouldBindIncomingGenerationToBeforeWhenCyclicSessionFinishesAfterOneStep()
    {
        // Given: A K=3 cyclic train session with L=100 and an equivalent one-step unrolled ordinary train.
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext unrolled = CyclicTrainSessionFixture.CreateUnrolled(source, 1);
        using TrainOperationTestContext cyclic = CyclicTrainSessionFixture.CreateCyclic(source, 100);
        using IOrdinarySessionOperation operation = CyclicTrainSessionFixture.AdmitPreparedTrain(cyclic, 100);

        // When: Exactly one step completes before FINISH.
        operation.Run(1);
        _ = operation.Finish();
        BackwardCacheTestContext.RequireSuccess(unrolled.Context, await unrolled.Run());

        // Then: State matches bit-for-bit and the sole witness joins before -> after directly.
        TrainOperationTests.RequireStateEquality(unrolled.Context, cyclic.Context);
        CyclicTrainSessionAssertions.AssertReportFilesMatchFinalUnrolledStep(
            unrolled.Context.ReportPath,
            cyclic.Context.ReportPath,
            "1",
            "00000000"
        );
        using JsonDocument actualReport = JsonDocument.Parse(File.ReadAllBytes(cyclic.Context.ReportPath));
        JsonElement evidence = actualReport.RootElement.GetProperty("provenance").GetProperty("update_evidence");
        JsonElement step = actualReport.RootElement.GetProperty("provenance").GetProperty("train_steps")[0];
        Assert.Equal(
            evidence.GetProperty("before").GetProperty("parameter_generation_id").GetString(),
            step.GetProperty("incoming_parameter_generation_id").GetString()
        );
    }

    /// <summary>Prepared cyclic train sessions enforce allowance, overrun and single-publication fences.</summary>
    [Fact]
    public void ShouldRefuseOverrunMismatchAndDoubleFinishWhenPreparedCyclicSessionIsMisused()
    {
        // Given: A K=3 cyclic train session with declared limit L=5.
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext cyclic = CyclicTrainSessionFixture.CreateCyclic(source, 5);
        RunnerDispatchRequest dispatch = cyclic.AdmitDispatch();

        // When: PrepareSession sees a mismatched declaredWork, and a valid owner sees overrun/post-finish calls.
        ArgumentException mismatch = Assert.Throws<ArgumentException>(() =>
            TrainOperation.PrepareSession(
                dispatch.Invocation,
                dispatch.Request,
                dispatch.RequestSha256,
                dispatch.PublicationPlan,
                dispatch.Execution,
                6
            )
        );
        using IOrdinarySessionOperation operation = TrainOperation
            .PrepareSession(
                dispatch.Invocation,
                dispatch.Request,
                dispatch.RequestSha256,
                dispatch.PublicationPlan,
                dispatch.Execution,
                5
            )
            .Operation;
        ArgumentException zeroRun = Assert.Throws<ArgumentException>(() => operation.Run(0));
        ArgumentException overrun = Assert.Throws<ArgumentException>(() => operation.Run(6));
        operation.Run(2);
        _ = operation.Finish();
        ArgumentException afterFinishRun = Assert.Throws<ArgumentException>(() => operation.Run(1));
        ArgumentException secondFinish = Assert.Throws<ArgumentException>(operation.Finish);

        // Then: Every misuse fails with its exact guard message while leaving the committed report intact.
        Assert.Contains("OPEN maximum must equal", mismatch.Message, StringComparison.Ordinal);
        Assert.Contains("remaining authenticated cycle allowance", zeroRun.Message, StringComparison.Ordinal);
        Assert.Contains("remaining authenticated cycle allowance", overrun.Message, StringComparison.Ordinal);
        Assert.Contains("remaining authenticated cycle allowance", afterFinishRun.Message, StringComparison.Ordinal);
        Assert.Contains("positive completed steps once", secondFinish.Message, StringComparison.Ordinal);
    }

    /// <summary>Live apphost --session cyclic train executes over framed pipes and matches unrolled train.</summary>
    [Fact]
    public async Task ShouldMatchUnrolledTrainWhenLiveEducationalAppHostRunsCyclicSession()
    {
        // Given: A K=3 cyclic train request (L=50) and an unrolled 5-step ordinary train from identical initial state.
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext unrolled = CyclicTrainSessionFixture.CreateUnrolled(source, 5);
        using TrainOperationTestContext cyclic = CyclicTrainSessionFixture.CreateCyclic(source, 50);
        cyclic.Context.SaveRequest();
        using SessionSourceFixture carrier = new();
        File.WriteAllBytes(
            Path.Combine(cyclic.Context.DirectoryPath, OrdinarySessionSourceArtifact.FileName),
            carrier.Bytes
        );

        // When: The built educational apphost executes OPEN -> RUN(2) -> EMPTY -> RUN(3) -> FINISH over stdin/stdout.
        LiveCyclicSessionResult result = await CyclicTrainSessionFixture.RunLiveCyclicSession(
            cyclic,
            carrier,
            50,
            [2, 3]
        );
        BackwardCacheTestContext.RequireSuccess(unrolled.Context, await unrolled.Run());

        // Then: Exit 0, empty stderr, five framed acknowledgments, bit-for-bit state parity, and valid witness.
        Assert.True(result.ExitCode == 0, $"Exit {result.ExitCode}; stderr: {result.Stderr}");
        Assert.Equal(string.Empty, result.Stderr);
        Assert.True(result.Frames.Length == 5, $"Frames={result.Frames.Length}; stderr: {result.Stderr}");
        Assert.Equal("ready", result.Frames[0].GetProperty("kind").GetString());
        Assert.Equal(50, result.Frames[0].GetProperty("session_work_limit").GetInt32());
        Assert.Equal(2, result.Frames[1].GetProperty("completed_total_work").GetInt32());
        Assert.Equal("empty", result.Frames[2].GetProperty("kind").GetString());
        Assert.Equal(5, result.Frames[3].GetProperty("completed_total_work").GetInt32());
        Assert.Equal("finished", result.Frames[4].GetProperty("kind").GetString());
        Assert.Equal(5, result.Frames[4].GetProperty("completed_total_work").GetInt32());
        TrainOperationTests.RequireStateEquality(unrolled.Context, cyclic.Context);
        CyclicTrainSessionAssertions.AssertReportFilesMatchFinalUnrolledStep(
            unrolled.Context.ReportPath,
            cyclic.Context.ReportPath,
            "5",
            "00000001"
        );
    }

    /// <summary>One-shot train refuses train_sequence_control with exit 2, exact error message and no state.</summary>
    [Fact]
    public async Task ShouldRefuseOneShotTrainWhenTrainSequenceControlIsPresent()
    {
        // Given: A valid cyclic train request invoked on the ordinary one-shot train doorway.
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext cyclic = CyclicTrainSessionFixture.CreateCyclic(source, 10);

        // When: The built educational apphost executes ordinary one-shot train.
        RunnerProcessParityTests.ProcessResult result = await cyclic.Run();

        // Then: Typed usage error refuses the request with its exact message and publishes no next-state files.
        Assert.True(result.ExitCode == 2, $"Exit {result.ExitCode}; stderr: {result.StandardError}");
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(cyclic.Context.ReportPath));
        Assert.Contains(
            "train_sequence_control is admitted only in ordinary train sessions",
            report.RootElement.GetProperty("error").GetProperty("message").GetString(),
            StringComparison.Ordinal
        );
        TrainOperationFailureTests.RequireNoState(cyclic.Context);
    }

    internal override async Task<CyclicSessionRefusalOutcome> RunDuplicatePairWithDeletedStepInputAsync(int workLimit)
    {
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext train = new(source, 2);
        train.Context.WriteArtifact(
            TrainSequenceContract.ControlRole,
            CyclicTrainSessionAssertions.FormatControlBytes(workLimit),
            ProtocolConstants.ContractId,
            "application/json"
        );
        train.Context.SaveRequest();
        using SessionSourceFixture carrier = new();
        File.WriteAllBytes(
            Path.Combine(train.Context.DirectoryPath, OrdinarySessionSourceArtifact.FileName),
            carrier.Bytes
        );
        CyclicTrainSessionAssertions.DeleteRequiredStepInput(train.Context.DirectoryPath);
        LiveCyclicSessionResult result = await CyclicTrainSessionFixture.RunLiveCyclicSession(
            train,
            carrier,
            workLimit,
            []
        );
        bool anyPublished =
            File.Exists(train.Context.ReportPath)
            || train.Context.Request["expected_outputs"]!
                .AsArray()
                .Any(output => File.Exists(train.Context.OutputPath(output!["name"]!.GetValue<string>())));
        return new CyclicSessionRefusalOutcome(
            ExitCode: result.ExitCode,
            FrameCount: result.Frames.Length,
            Stderr: result.Stderr,
            AnyNextStateOutputPublished: anyPublished
        );
    }

    internal override async Task<CyclicSessionRefusalOutcome> RunOpenLimitMismatchWithCorruptStepInputAsync(
        int controlLimit,
        int openLimit
    )
    {
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext train = CyclicTrainSessionFixture.CreateCyclic(source, controlLimit);
        train.Context.WriteArtifact(
            "step_00000000_input",
            CyclicTrainSessionAssertions.CorruptStepInputBytes,
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1"
        );
        train.Context.SaveRequest();
        using SessionSourceFixture carrier = new();
        File.WriteAllBytes(
            Path.Combine(train.Context.DirectoryPath, OrdinarySessionSourceArtifact.FileName),
            carrier.Bytes
        );
        LiveCyclicSessionResult result = await CyclicTrainSessionFixture.RunLiveCyclicSession(
            train,
            carrier,
            openLimit,
            []
        );
        TrainOperationFailureTests.RequireNoState(train.Context);
        bool anyNextState = train.Context.Request["expected_outputs"]!
            .AsArray()
            .Any(output => File.Exists(train.Context.OutputPath(output!["name"]!.GetValue<string>())));
        return new CyclicSessionRefusalOutcome(
            ExitCode: result.ExitCode,
            FrameCount: result.Frames.Length,
            Stderr: result.Stderr,
            AnyNextStateOutputPublished: anyNextState
        );
    }
}

/// <summary>Measures caller allocations without concurrent test collections.</summary>
[Collection(nameof(SerialAllocationMeasurements))]
[Trait("Category", "Allocation")]
public sealed class CyclicTrainSessionAllocationTests
{
    /// <summary>Preparation allocation follows fixed K pairs rather than the declared session work limit.</summary>
    [Fact]
    public void ShouldKeepPreparationAllocationBoundedWhenCyclicStepLimitIsMaximum()
    {
        // Given: Identical K=3 cyclic train requests with small (L=3) versus maximum (L=int.MaxValue) limits,
        // warmed for both limits before measuring on a fresh dedicated thread so JIT and pool noise stay out.
        using ApplyOptimizerTestContext source = new();
        int[] limits = [3, int.MaxValue];
        foreach (int limit in limits)
        {
            _ = MeasurePreparationBytes(source, limit);
        }

        // When: Managed allocations are measured around PrepareSession with no RUN calls on a fresh thread.
        long[] allocated = new long[2];
        Exception? failure = null;
        Thread measurementThread = new(() =>
        {
            try
            {
                for (int index = 0; index < limits.Length; index++)
                {
                    allocated[index] = MeasurePreparationBytes(source, limits[index]);
                }
            }
            catch (Exception error)
            {
                failure = error;
            }
        })
        {
            IsBackground = true,
        };
        measurementThread.Start();
        measurementThread.Join();
        if (failure is not null)
        {
            ExceptionDispatchInfo.Capture(failure).Throw();
        }

        // Then: Maximum step_count does not cause L-proportional managed allocation.
        Assert.True(
            allocated[1] <= allocated[0] + 64 * 1024,
            $"Preparation bytes: small={allocated[0]}, maximum={allocated[1]}."
        );
    }

    private static long MeasurePreparationBytes(ApplyOptimizerTestContext source, int limit)
    {
        using TrainOperationTestContext cyclic = CyclicTrainSessionFixture.CreateCyclic(source, limit);
        RunnerDispatchRequest dispatch = cyclic.AdmitDispatch();
        long before = GC.GetAllocatedBytesForCurrentThread();
        using IOrdinarySessionOperation operation = TrainOperation
            .PrepareSession(
                dispatch.Invocation,
                dispatch.Request,
                dispatch.RequestSha256,
                dispatch.PublicationPlan,
                dispatch.Execution,
                limit
            )
            .Operation;
        long bytes = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.Equal(limit, operation.WorkLimit);
        return bytes;
    }
}
