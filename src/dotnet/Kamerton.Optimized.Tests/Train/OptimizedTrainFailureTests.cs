using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Train;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.RunnerSupport;
using Kamerton.TestSupport.Optimizer;
using Xunit;

namespace Kamerton.Optimized.Tests.Train;

/// <summary>
/// Closed sequence refusal and whole-request atomicity, including failure after a valid private prefix.
/// </summary>
public sealed class OptimizedTrainFailureTests
{
    /// <summary>
    /// A late allocation failure discards completed private training instead of escaping the protocol boundary.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-private-prefix-allocation-failure")]
    [InlineData(true, Label = "bf16-private-prefix-allocation-failure")]
    public void ShouldPublishOnlyFailedReportWhenAllocationFailsAfterPrivateTraining(bool bfloat16)
    {
        // Given: A real two-step request and a once-only fault at the report-last publication boundary.
        using OptimizedTrainProcessContext context = new(bfloat16, count: 2);
        OptimizedRunnerDispatchRequest dispatch = context.AdmitDispatch();
        Dictionary<string, byte[]> before = context.Process.InputBytes();
        int completedPrivatePrefixes = 0;
        // When: Actual private native training completes before an injected allocation failure.
        int code = OptimizedTrainOperation.Execute(dispatch, () =>
        {
            completedPrivatePrefixes++;
            Assert.False(File.Exists(context.Process.ReportPath));
            OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
#pragma warning disable CA2201 // negative control: raw runtime OOM proves allocation classification, no partial state.
            throw new OutOfMemoryException("TEST_ONLY:before train publication");
#pragma warning restore CA2201
        });
        // Then: The admitted failure is in-band, with no partial state, success report or private step evidence.
        Assert.Equal(1, completedPrivatePrefixes);
        Assert.Equal(1, code);
        OptimizedForwardVariantTests.RequireReport(context.Process, "failed", 1, "allocation_failed", null);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        RequireEmptyFailure(context.Process, 1, authenticated: true);
    }

    /// <summary>
    /// The session's existing failure delegate preserves the same allocation taxonomy after a private prefix.
    /// </summary>
    [Fact]
    public void ShouldDiscardSessionPrefixWhenAllocationFailureIsReported()
    {
        // Given: A real native owner with two required steps and its ordinary session failure delegate.
        using OptimizedTrainProcessContext context = new(count: 2);
        (IOrdinarySessionOperation preparedOperation, Func<Exception, int> failure) =
            OptimizedTrainOperation.PrepareSession(context.AdmitDispatch(), 2);
        using IOrdinarySessionOperation operation = preparedOperation;
        Dictionary<string, byte[]> before = context.Process.InputBytes();
        // When: One private native step completes and the session catches an allocation exception.
        operation.Run(1);
        Assert.False(File.Exists(context.Process.ReportPath));
#pragma warning disable CA2201 // negative control: raw OOM proves session failure classification and atomicity.
        OutOfMemoryException allocationFailure = new("TEST_ONLY:session allocation");
#pragma warning restore CA2201
        int code = failure(allocationFailure);
        // Then: No native prefix is published or advertised; only the existing failed allocation report is emitted.
        Assert.Equal(1, code);
        OptimizedForwardVariantTests.RequireReport(context.Process, "failed", 1, "allocation_failed", null);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        RequireEmptyFailure(context.Process, 1, authenticated: true);
    }

    /// <summary>
    /// Role grammar and ordinal admission reject malformed finite sequences without publishing partial results.
    /// </summary>
    [Theory]
    [InlineData("empty", 2, Label = "empty-sequence")]
    [InlineData("gap", 2, Label = "noncontiguous-ordinal")]
    [InlineData("short", 2, Label = "short-ordinal")]
    [InlineData("long", 2, Label = "long-ordinal")]
    [InlineData("missing-pair", 2, Label = "missing-target-pair")]
    [InlineData("duplicate-pair", 2, Label = "duplicate-step-input")]
    [InlineData("bare-input", 2, Label = "bare-train-step-role")]
    [InlineData("missing-freeze", 2, Label = "missing-shared-freeze")]
    [InlineData("missing-state-output", 2, Label = "missing-final-state-member")]
    [InlineData("step-output", 2, Label = "forbidden-step-output")]
    [InlineData("diagnostics", 2, Label = "unsupported-train-diagnostic-role")]
    [InlineData("wrong-contract", 2, Label = "step-contract-mismatch")]
    [InlineData("record-role", 2, Label = "transport-role-is-not-tensor-name")]
    [InlineData("record-budget", 4, Label = "record-name-exceeds-file-budget")]
    [InlineData("record-name", 2, Label = "within-budget-wrong-tensor-name")]
    [InlineData("record-crc", 4, Label = "wrong-name-with-invalid-crc")]
    [InlineData("later-shape", 2, Label = "invalid-later-target-shape")]
    [InlineData("stale-later", 4, Label = "stale-later-target-digest")]
    public async Task ShouldRejectMalformedSequenceWhenAnyRequiredStepOrStateRoleIsInvalid(
        string mutation,
        int expectedExit
    )
    {
        // Given: A finite two-step request with one explicit sequence, shape or original identity defect.
        using OptimizedTrainProcessContext context = new(count: 2);
        OptimizedTrainRequestMutations.Mutate(context, mutation);
        Dictionary<string, byte[]> before = context.Process.InputBytes();

        // When: The actual train executable admits/authenticates the full request.
        Assert.Equal(expectedExit, await context.Run());

        // Then: Every source survives and no per-step or final state is published.
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
        if (mutation == "stale-later")
        {
            OptimizedForwardVariantTests.RequireReport(
                context.Process,
                "io_or_format_error",
                4,
                "invalid_artifact",
                null
            );
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
            Assert.Equal(
                "Input step_00000001_target SHA-256 does not match.",
                report.RootElement.GetProperty("error").GetProperty("message").GetString()
            );
            Assert.Equal(
                [context.Process.ReportPath],
                Directory.GetFiles(Path.Combine(context.Process.DirectoryPath, "outputs"))
            );
        }
        RequireEmptyFailure(context.Process, expectedExit);
    }

    /// <summary>
    /// A numerically failed second step cannot leak the valid first step as committed state or report evidence.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-late-overflow")]
    [InlineData(true, Label = "bf16-late-overflow")]
    public async Task ShouldDiscardPrivatePrefixWhenSecondStepOverflows(bool bfloat16)
    {
        // Given: A demonstrably successful first step and finite original later targets whose loss overflows.
        using OptimizedTrainProcessContext prefix = new(bfloat16);
        using OptimizedTrainProcessContext failed = new(bfloat16, count: 2);
        failed.SetTarget(1, [1.0E20F, 1.0E20F, 1.0E20F, 1.0E20F]);
        Dictionary<string, byte[]> before = failed.Process.InputBytes();

        // When: The first process proves the prefix and the two-step process fails strict arithmetic later.
        Assert.Equal(0, await prefix.Run());
        Assert.Equal(3, await failed.Run());

        // Then: Private progress is absent from both artifacts and report; original state remains recoverable
        // unchanged.
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        OptimizedForwardFailureTests.RequireNoOutputs(failed.Process);
        RequireEmptyFailure(failed.Process, 3, authenticated: true);
    }

    /// <summary>
    /// Final publication collision rolls back every earlier state member and suppresses all private train rows.
    /// </summary>
    [Fact]
    public async Task ShouldRollBackEveryStateMemberWhenFinalDestinationExists()
    {
        // Given: A collision on the final declared state output after two otherwise valid steps.
        using OptimizedTrainProcessContext context = new(count: 2);
        byte[] sentinel = [17, 29, 41];
        File.WriteAllBytes(context.Process.OutputPath("next_neuron_reset_ledger"), sentinel);

        // When: The real executable reaches report-last publication.
        Assert.Equal(4, await context.Run());

        // Then: Existing bytes survive, earlier destinations roll back, and no train row claims adoption.
        Assert.Equal(sentinel, File.ReadAllBytes(context.Process.OutputPath("next_neuron_reset_ledger")));
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process, "next_neuron_reset_ledger");
        RequireEmptyFailure(context.Process, 4, authenticated: true);
    }

    /// <summary>
    /// Later-state continuation requires its actual producer, not merely a self-consistent descriptor.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "unproven-later-state")]
    [InlineData(true, Label = "authenticated-state-report")]
    public async Task ShouldRequireActualProducerWhenLaterStateIsContinued(bool suppliedReport)
    {
        // Given: Real produced train outputs moved into another process request, with or without the actual producer
        // report.
        using OptimizedTrainProcessContext first = new();
        using OptimizedTrainProcessContext next = new();
        Assert.Equal(0, await first.Run());
        using JsonDocument produced = JsonDocument.Parse(File.ReadAllBytes(first.Process.ReportPath));
        foreach (JsonElement output in produced.RootElement.GetProperty("outputs").EnumerateArray())
        {
            string role = output.GetProperty("name").GetString()!;
            next.Step.WriteArtifact(
                role[5..],
                File.ReadAllBytes(first.Process.OutputPath(role)),
                output.GetProperty("contract_id").GetString()!
            );
        }

        if (suppliedReport)
        {
            next.Step.WriteArtifact(
                "parameter_state_report",
                File.ReadAllBytes(first.Process.ReportPath),
                ProtocolConstants.ContractId
            );
        }

        // When: A second actual process authenticates its producer before continuation.
        Assert.Equal(suppliedReport ? 0 : 2, await next.Run());

        // Then: The exact produced generation continues, or absent authority refuses with no output.
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(next.Process.ReportPath));
        if (suppliedReport)
        {
            JsonElement before = report
                .RootElement.GetProperty("provenance")
                .GetProperty("update_evidence")
                .GetProperty("before");
            JsonElement after = produced
                .RootElement.GetProperty("provenance")
                .GetProperty("update_evidence")
                .GetProperty("after");
            Assert.Equal(
                after.GetProperty("parameter_generation_id").GetString(),
                before.GetProperty("parameter_generation_id").GetString()
            );
            Assert.Equal(
                "2",
                report
                    .RootElement.GetProperty("provenance")
                    .GetProperty("update_evidence")
                    .GetProperty("after")
                    .GetProperty("update_count")
                    .GetString()
            );
        }
        else
        {
            OptimizedForwardFailureTests.RequireNoOutputs(next.Process);
            RequireEmptyFailure(next.Process, 2);
        }
    }

    internal static void RequireSourceConfiguration(OptimizedForwardProcessContext context, bool authenticated)
    {
        OptimizerSourceConfigurationAssertions.Require(
            context.ReportPath,
            Path.Combine(context.DirectoryPath, "optimizer_state"),
            authenticated
        );
    }

    internal static void RequireEmptyFailure(
        OptimizedForwardProcessContext context,
        int exit,
        bool authenticated = false
    )
    {
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        Assert.Equal(exit, report.RootElement.GetProperty("exit_code").GetInt32());
        JsonElement provenance = report.RootElement.GetProperty("provenance");
        RequireSourceConfiguration(context, authenticated);
        Assert.Empty(provenance.GetProperty("train_steps").EnumerateArray());
        Assert.Empty(provenance.GetProperty("snapshots").EnumerateArray());
        Assert.Equal(JsonValueKind.Null, provenance.GetProperty("update_evidence").ValueKind);
    }
}
