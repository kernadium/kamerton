using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Train;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.Train;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.RequestContracts;
using Kamerton.RunnerSupport.Session;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Optimized.Tests.Session;

/// <summary>Live dotnet_optimized cyclic train_sequence_control sessions over NativeSessionClient.</summary>
public sealed class NativeCyclicTrainSessionTests : CyclicTrainPrecedenceSuite
{
    /// <summary>Multi-RUN wrapped cyclic train with early FINISH matches unrolled ordinary train bit-for-bit.</summary>
    /// <param name="bfloat16">Whether compute storage uses BFloat16 rather than FP32.</param>
    [Theory]
    [InlineData(false, Label = "fp32-wrapped-early-finish")]
    [InlineData(true, Label = "bf16-wrapped-early-finish")]
    public async Task ShouldMatchUnrolledOrdinaryTrainWhenOptimizedCyclicSessionWrapsAndFinishesEarly(bool bfloat16)
    {
        // Given: Identical initial states with K=3 distinct pairs, L=int.MaxValue, and a 6-step unrolled reference.
        using OptimizedTrainProcessContext unrolled = CreateUnrolled(bfloat16, stepCount: 6);
        using OptimizedTrainProcessContext cyclic = CreateCyclic(bfloat16, stepLimit: int.MaxValue);
        using NativeSessionClient session = new(
            cyclic.Process.DirectoryPath,
            cyclic.Process.ReportPath,
            cyclic.Process.Request,
            int.MaxValue
        );

        // When: Three RUNs separated by EMPTY wrap past K and FINISH early at 6 < L on non-zero pair 2.
        JsonElement ready = await session.Ready();
        Assert.Equal("ready", ready.GetProperty("kind").GetString());
        Assert.Equal(int.MaxValue, ready.GetProperty("session_work_limit").GetInt32());
        Assert.Equal(2, (await session.Run(2)).GetProperty("completed_total_work").GetInt32());
        Assert.False(File.Exists(cyclic.Process.ReportPath));
        _ = await session.Empty();
        Assert.Equal(5, (await session.Run(3)).GetProperty("completed_total_work").GetInt32());
        Assert.Equal(6, (await session.Run(1)).GetProperty("completed_total_work").GetInt32());
        JsonElement finished = await session.Finish();
        int exit = await session.Exit();
        Assert.True(exit == 0, $"Exit {exit}; stderr: {session.StderrText}");
        Assert.Equal(string.Empty, session.StderrText);
        Assert.Equal(0, await unrolled.Run());

        // Then: All four state outputs and the single final-step provenance witness match unrolled execution.
        Assert.Equal("finished", finished.GetProperty("kind").GetString());
        Assert.Equal(6, finished.GetProperty("completed_total_work").GetInt32());
        RequireStateOutputsEqual(unrolled, cyclic);
        CyclicTrainSessionAssertions.AssertReportFilesMatchFinalUnrolledStep(
            unrolled.Process.ReportPath,
            cyclic.Process.ReportPath,
            "6",
            "00000002"
        );
    }

    /// <summary>Early FINISH after one step binds incoming_parameter_generation_id to the before state.</summary>
    /// <param name="bfloat16">Whether compute storage uses BFloat16 rather than FP32.</param>
    [Theory]
    [InlineData(false, Label = "fp32-single-step-cyclic")]
    [InlineData(true, Label = "bf16-single-step-cyclic")]
    public async Task ShouldBindSingleStepIncomingGenerationWhenCyclicOptimizedSessionFinishesAtOne(bool bfloat16)
    {
        // Given: A K=3 cyclic train session with L=10 and a 1-step unrolled ordinary train reference.
        using OptimizedTrainProcessContext unrolled = CreateUnrolled(bfloat16, stepCount: 1);
        using OptimizedTrainProcessContext cyclic = CreateCyclic(bfloat16, stepLimit: 10);
        using NativeSessionClient session = new(
            cyclic.Process.DirectoryPath,
            cyclic.Process.ReportPath,
            cyclic.Process.Request,
            10
        );

        // When: The session completes 1 step (< K) and finishes immediately.
        _ = await session.Ready();
        Assert.Equal(1, (await session.Run(1)).GetProperty("completed_total_work").GetInt32());
        JsonElement finished = await session.Finish();
        int exit = await session.Exit();
        Assert.True(exit == 0, $"Exit {exit}; stderr: {session.StderrText}");
        Assert.Equal(string.Empty, session.StderrText);
        Assert.Equal(0, await unrolled.Run());

        // Then: State bytes match, update_count advances by 1, and incoming generation equals before.
        Assert.Equal(1, finished.GetProperty("completed_total_work").GetInt32());
        RequireStateOutputsEqual(unrolled, cyclic);
        CyclicTrainSessionAssertions.AssertReportFilesMatchFinalUnrolledStep(
            unrolled.Process.ReportPath,
            cyclic.Process.ReportPath,
            "1",
            "00000000"
        );
    }

    /// <summary>One-shot dotnet_optimized train refuses train_sequence_control with exit 2 and no outputs.</summary>
    [Fact]
    public async Task ShouldRefuseOneShotOptimizedTrainWhenTrainSequenceControlIsPresent()
    {
        // Given: A valid cyclic train request sent to the ordinary one-shot train doorway.
        using OptimizedTrainProcessContext cyclic = CreateCyclic(bfloat16: false, stepLimit: 10);

        // When: The built optimized apphost runs one-shot train.
        int exit = await cyclic.Run();

        // Then: Exit 2 usage error with the exact message is reported and no next-state files are published.
        Assert.Equal(2, exit);
        OptimizedForwardVariantTests.RequireReport(
            cyclic.Process,
            "usage_or_configuration_error",
            2,
            "invalid_request_or_configuration",
            null
        );
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(cyclic.Process.ReportPath));
        Assert.Contains(
            "train_sequence_control is admitted only in ordinary train sessions",
            report.RootElement.GetProperty("error").GetProperty("message").GetString(),
            StringComparison.Ordinal
        );
        OptimizedForwardFailureTests.RequireNoOutputs(cyclic.Process);
    }

    /// <summary>Malformed cyclic train controls, duplicate keys and OPEN limits fail closed before READY.</summary>
    /// <param name="scenario">The planted OPEN or control defect under test.</param>
    /// <param name="expectedMessage">The exact expected stderr refusal message substring.</param>
    [Theory]
    [InlineData("step-count-mismatch", "OPEN maximum must equal", Label = "open-work-limit-differs-from-step-count")]
    [InlineData(
        "step-count-below-k",
        "integer K <= step_count <= 2147483647",
        Label = "step-count-less-than-pair-count"
    )]
    [InlineData(
        "duplicate-pair",
        "distinct (input, target) artifact pair identities",
        Label = "repeated-input-target-pair"
    )]
    [InlineData("noncanonical-control", "integer K <= step_count <= 2147483647", Label = "noncanonical-control-json")]
    [InlineData("duplicate-key-control", "integer K <= step_count <= 2147483647", Label = "duplicate-key-control-json")]
    public async Task ShouldRefuseBeforeReadyWhenCyclicTrainOpenIsMalformed(string scenario, string expectedMessage)
    {
        // Given: A cyclic train OPEN request containing one exact planted control or pair defect.
        int controlLimit = scenario == "step-count-below-k" ? 2 : 10;
        int openLimit = scenario == "step-count-mismatch" ? 11 : controlLimit;
        using OptimizedTrainProcessContext context = CreateCyclic(bfloat16: false, stepLimit: controlLimit);
        ApplyPreReadyDefect(context, scenario);

        // When: The live apphost admits the OPEN frame.
        CyclicSessionRefusalOutcome outcome = await RunPreReadyRefusalAsync(context, openLimit);

        // Then: The session refuses before READY with exit 2, zero frames, the exact stderr message, and zero outputs.
        Assert.True(outcome.ExitCode == 2, $"Exit {outcome.ExitCode}; stderr: {outcome.Stderr}");
        Assert.True(outcome.FrameCount == 0, $"Unexpected frames={outcome.FrameCount}; stderr: {outcome.Stderr}");
        Assert.Contains(expectedMessage, outcome.Stderr, StringComparison.Ordinal);
        Assert.False(outcome.AnyNextStateOutputPublished);
    }

    /// <summary>Invalid post-READY commands and non-cyclic partial FINISH fail closed before publication.</summary>
    /// <param name="scenario">The planted post-READY session control defect under test.</param>
    /// <param name="expectedMessage">The exact expected stderr refusal message substring.</param>
    [Theory]
    [InlineData("zero-work-finish", "positive completed session work", Label = "finish-at-zero-completed-steps")]
    [InlineData("overrun-work", "exceeds the immutable cumulative", Label = "cumulative-run-exceeds-limit")]
    [InlineData(
        "non-cyclic-early-finish",
        "exact complete declared ordinary prefix",
        Label = "plain-train-rejects-partial-finish"
    )]
    public async Task ShouldRefusePublicationWhenTrainSessionCommandsAreInvalid(string scenario, string expectedMessage)
    {
        // Given: A valid live optimized train session (cyclic or plain) ready to receive control commands.
        bool nonCyclic = scenario == "non-cyclic-early-finish";
        int limit = scenario switch
        {
            "overrun-work" => 4,
            "non-cyclic-early-finish" => 2,
            _ => 10,
        };
        using OptimizedTrainProcessContext context = nonCyclic
            ? new OptimizedTrainProcessContext(count: 2)
            : CreateCyclic(bfloat16: false, stepLimit: limit);

        // When: The client sends an invalid RUN overrun or premature FINISH command.
        using NativeSessionClient session = new(
            context.Process.DirectoryPath,
            context.Process.ReportPath,
            context.Process.Request,
            limit
        );
        _ = await session.Ready();
        await RunInvalidCommandSequence(session, scenario);
        int exit = await session.Exit();

        // Then: The session exits with usage error 2, the exact refusal message, and zero next-state files.
        Assert.True(exit == 2, $"Exit {exit}; stderr: {session.StderrText}");
        Assert.Contains(expectedMessage, session.StderrText, StringComparison.Ordinal);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
    }

    internal override async Task<CyclicSessionRefusalOutcome> RunDuplicatePairWithDeletedStepInputAsync(int workLimit)
    {
        using OptimizedTrainProcessContext context = CreateCyclic(bfloat16: false, stepLimit: workLimit);
        context.SetTarget(1, CyclicTrainSessionAssertions.Targets[0]);
        CyclicTrainSessionAssertions.DeleteRequiredStepInput(context.Process.DirectoryPath);
        CyclicSessionRefusalOutcome outcome = await RunPreReadyRefusalAsync(context, workLimit);
        Assert.False(File.Exists(context.Process.ReportPath));
        return outcome;
    }

    internal override async Task<CyclicSessionRefusalOutcome> RunOpenLimitMismatchWithCorruptStepInputAsync(
        int controlLimit,
        int openLimit
    )
    {
        using OptimizedTrainProcessContext context = CreateCyclic(bfloat16: false, stepLimit: controlLimit);
        context.Process.WriteArtifact(
            "step_00000000_input",
            CyclicTrainSessionAssertions.CorruptStepInputBytes,
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1"
        );
        return await RunPreReadyRefusalAsync(context, openLimit);
    }

    private static async Task<CyclicSessionRefusalOutcome> RunPreReadyRefusalAsync(
        OptimizedTrainProcessContext context,
        int openLimit
    )
    {
        using NativeSessionClient session = new(
            context.Process.DirectoryPath,
            context.Process.ReportPath,
            context.Process.Request,
            openLimit
        );
        int frameCount = await session.ReadAllResponseFrameCount();
        int exit = await session.Exit();
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
        bool anyNextState = OptimizedTrainOperationTests.StateRoles.Any(role =>
            File.Exists(context.Process.OutputPath(role))
        );
        return new CyclicSessionRefusalOutcome(
            ExitCode: exit,
            FrameCount: frameCount,
            Stderr: session.StderrText,
            AnyNextStateOutputPublished: anyNextState
        );
    }

    private static void ApplyPreReadyDefect(OptimizedTrainProcessContext context, string scenario)
    {
        if (scenario == "duplicate-pair")
        {
            context.SetTarget(1, CyclicTrainSessionAssertions.Targets[0]);
        }
        else if (scenario == "noncanonical-control")
        {
            context.Process.WriteArtifact(
                TrainSequenceContract.ControlRole,
                Encoding.UTF8.GetBytes(" {\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":10}"),
                ProtocolConstants.ContractId,
                "application/json"
            );
        }
        else if (scenario == "duplicate-key-control")
        {
            context.Process.WriteArtifact(
                TrainSequenceContract.ControlRole,
                Encoding.UTF8.GetBytes(
                    "{\"schema\":\"kamerton.train-sequence-control/v1\",\"step_count\":10,\"step_count\":10}"
                ),
                ProtocolConstants.ContractId,
                "application/json"
            );
        }
    }

    private static async Task RunInvalidCommandSequence(NativeSessionClient session, string scenario)
    {
        if (scenario == "zero-work-finish")
        {
            await Assert.ThrowsAsync<EndOfStreamException>(session.Finish);
        }
        else if (scenario == "overrun-work")
        {
            Assert.Equal(3, (await session.Run(3)).GetProperty("completed_total_work").GetInt32());
            await Assert.ThrowsAsync<EndOfStreamException>(() => session.Run(2));
        }
        else
        {
            Assert.Equal(1, (await session.Run(1)).GetProperty("completed_total_work").GetInt32());
            await Assert.ThrowsAsync<EndOfStreamException>(session.Finish);
        }
    }

    private static OptimizedTrainProcessContext CreateUnrolled(bool bfloat16, int stepCount)
    {
        OptimizedTrainProcessContext unrolled = new(bfloat16: bfloat16, count: stepCount);
        CyclicTrainSessionAssertions.PopulateUnrolledTargets(stepCount, unrolled.SetTarget);
        return unrolled;
    }

    internal static OptimizedTrainProcessContext CreateCyclic(bool bfloat16, int stepLimit)
    {
        OptimizedTrainProcessContext cyclic = new(
            bfloat16: bfloat16,
            count: CyclicTrainSessionAssertions.Targets.Length
        );
        CyclicTrainSessionAssertions.PopulateCyclicTargets(cyclic.SetTarget);
        cyclic.Process.WriteArtifact(
            TrainSequenceContract.ControlRole,
            CyclicTrainSessionAssertions.FormatControlBytes(stepLimit),
            ProtocolConstants.ContractId,
            "application/json"
        );
        return cyclic;
    }

    private static void RequireStateOutputsEqual(
        OptimizedTrainProcessContext expected,
        OptimizedTrainProcessContext actual
    )
    {
        foreach (string role in OptimizedTrainOperationTests.StateRoles)
        {
            Assert.Equal(
                File.ReadAllBytes(expected.Process.OutputPath(role)),
                File.ReadAllBytes(actual.Process.OutputPath(role))
            );
        }
    }
}

/// <summary>Measures caller allocations without concurrent test collections.</summary>
[Collection(nameof(SerialAllocationMeasurements))]
[Trait("Category", "Allocation")]
public sealed class NativeCyclicTrainSessionAllocationTests
{
    /// <summary>Preparation allocation stays independent of L even at the int.MaxValue safety bound.</summary>
    /// <param name="bfloat16">Whether compute storage uses BFloat16 rather than FP32.</param>
    [Theory]
    [InlineData(false, Label = "fp32-bounded-preparation")]
    [InlineData(true, Label = "bf16-bounded-preparation")]
    public void ShouldKeepCallerPreparationAllocationBoundedWhenCyclicTrainLimitIsMaximum(bool bfloat16)
    {
        // Given: Identical K=3 cyclic train requests differing only in L (3 vs int.MaxValue).
        int[] limits = [3, int.MaxValue];
        long[] allocated = new long[2];

        // When: Caller-thread allocation is measured around PrepareSession for each limit.
        for (int index = 0; index < limits.Length; index++)
        {
            using OptimizedTrainProcessContext context = NativeCyclicTrainSessionTests.CreateCyclic(
                bfloat16,
                limits[index]
            );
            OptimizedRunnerDispatchRequest dispatch = context.AdmitDispatch();
            long before = GC.GetAllocatedBytesForCurrentThread();
            using IOrdinarySessionOperation operation = OptimizedTrainOperation
                .PrepareSession(dispatch, limits[index])
                .Operation;
            allocated[index] = GC.GetAllocatedBytesForCurrentThread() - before;
            Assert.Equal(limits[index], operation.WorkLimit);
            Assert.Equal(OrdinarySessionCompletionPolicy.PositivePrefixWithinLimit, operation.CompletionPolicy);
            ArgumentException zeroFinish = Assert.Throws<ArgumentException>(operation.Finish);
            Assert.Contains("positive completed steps once", zeroFinish.Message, StringComparison.Ordinal);
        }

        // Then: Preparation allocation does not scale with L.
        Assert.True(
            allocated[1] <= allocated[0] + 64 * 1024,
            $"Caller preparation bytes: small={allocated[0]}, maximum={allocated[1]}."
        );
    }
}
