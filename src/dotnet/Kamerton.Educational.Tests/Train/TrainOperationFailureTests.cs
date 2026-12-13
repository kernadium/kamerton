using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner;
using Kamerton.Educational.Runner.Train;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Runner;
using Kamerton.Educational.Tests.TrainStep;
using Kamerton.RunnerSupport;
using Kamerton.TestSupport.Optimizer;
using Xunit;

namespace Kamerton.Educational.Tests.Train;

/// <summary>Sequence grammar and late numerical/publication failures never expose private intermediate steps.</summary>
public sealed class TrainOperationFailureTests
{
    /// <summary>The shared grammar parser returns only an ordinal and role, never an engine input pair.</summary>
    [Theory]
    [InlineData("step_00000000_input", 0, "input", Label = "first-input")]
    [InlineData("step_00000000_target", 0, "target", Label = "first-target")]
    [InlineData("step_99999999_input", 99999999, "input", Label = "last-eight-digit-input")]
    [InlineData("step_99999999_target", 99999999, "target", Label = "last-eight-digit-target")]
    public void ShouldReturnOrdinalAndRoleWhenTrainStepNameIsCanonical(string name, int ordinal, string role)
    {
        // Given: An exact PROTOCOL-001 step-role name, independent of an engine request's artifact identity.
        // When: The shared request-mechanics parser admits the name.
        (int Ordinal, string Role) result = TrainStepInputPairs.ParseStepName(name);
        // Then: Ordinal interpretation and role spelling are unchanged at both grammar boundaries.
        Assert.Equal((ordinal, role), result);
    }

    /// <summary>
    /// Prefix, length and role checks precede ordinal parsing, with the existing role failure; only eight canonical
    /// ASCII decimal digits identify a finite train step ordinal, with its own failure.
    /// </summary>
    [Theory]
    [InlineData("", "train step roles require exactly eight digits and input or target.", Label = "empty-name")]
    [InlineData(
        "xxxx_00000000_input",
        "train step roles require exactly eight digits and input or target.",
        Label = "missing-step-prefix"
    )]
    [InlineData(
        "xxxx_abcdefgh_input",
        "train step roles require exactly eight digits and input or target.",
        Label = "prefix-before-ordinal"
    )]
    [InlineData(
        "Step_00000000_input",
        "train step roles require exactly eight digits and input or target.",
        Label = "prefix-case"
    )]
    [InlineData(
        "step_0000000_input",
        "train step roles require exactly eight digits and input or target.",
        Label = "short-ordinal"
    )]
    [InlineData(
        "step_000000000_target",
        "train step roles require exactly eight digits and input or target.",
        Label = "long-ordinal"
    )]
    [InlineData(
        "step_00000000_INPUT",
        "train step roles require exactly eight digits and input or target.",
        Label = "role-case"
    )]
    [InlineData(
        "step_00000000_other",
        "train step roles require exactly eight digits and input or target.",
        Label = "unknown-role"
    )]
    [InlineData(
        "step_0000000a_input",
        "train ordinals must use eight canonical ASCII digits.",
        Label = "letter-in-ordinal"
    )]
    [InlineData(
        "step_+0000000_input",
        "train ordinals must use eight canonical ASCII digits.",
        Label = "signed-ordinal"
    )]
    [InlineData(
        "step_ 0000000_target",
        "train ordinals must use eight canonical ASCII digits.",
        Label = "whitespace-in-ordinal"
    )]
    [InlineData(
        "step_0000000\u0661_target",
        "train ordinals must use eight canonical ASCII digits.",
        Label = "non-ascii-digit"
    )]
    public void ShouldKeepTypedFailureWhenTrainStepNameIsNotCanonical(string name, string message)
    {
        // Given: One adjacent contradiction to the exact prefix, eight-digit width, role suffix or ordinal digits.
        // When: The shared parser rejects the name, the role shape before looking at ordinal digits.
        ArgumentException error = Assert.Throws<ArgumentException>(() => TrainStepInputPairs.ParseStepName(name));
        // Then: Existing callers retain the same typed usage failure and explanatory message of that cause.
        Assert.Equal(message, error.Message);
    }

    /// <summary>The standalone grammar leaf refuses null instead of assuming a prior request reader.</summary>
    [Fact]
    public void ShouldRejectNullWhenTrainStepNameParserIsCalledDirectly()
    {
        // Given: The shared parser is called without an already-admitted artifact reference.
        // When: A null name reaches its explicit boundary.
        ArgumentNullException error = Assert.Throws<ArgumentNullException>(() =>
            TrainStepInputPairs.ParseStepName(null!)
        );
        // Then: Missing input is distinct from malformed nonnull protocol syntax.
        Assert.Equal("name", error.ParamName);
    }

    /// <summary>
    /// A late allocation failure retires the private native trajectory without adopting any final state.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-private-prefix-allocation-failure")]
    [InlineData(true, Label = "bf16-private-prefix-allocation-failure")]
    public void ShouldPublishOnlyFailedReportWhenAllocationFailsAfterPrivateTraining(bool bfloat16)
    {
        // Given: A real two-step request and a once-only fault before its report-last publication.
        using ApplyOptimizerTestContext source = new(bfloat16: bfloat16);
        using TrainOperationTestContext train = new(source, 2);
        RunnerDispatchRequest dispatch = train.AdmitDispatch();
        int completedPrivatePrefixes = 0;
        // When: Actual private native training completes before an injected allocation failure.
        int code = TrainOperation.Execute(
            dispatch.Invocation,
            dispatch.Request,
            dispatch.RequestSha256,
            dispatch.PublicationPlan,
            dispatch.Execution,
            () =>
            {
                completedPrivatePrefixes++;
                Assert.False(File.Exists(train.Context.ReportPath));
#pragma warning disable CA2201 // negative control: raw runtime OOM proves allocation classification, no partial state.
                throw new OutOfMemoryException("TEST_ONLY:before train publication");
#pragma warning restore CA2201
            }
        );
        // Then: The original inputs survive and only the existing failed allocation report is published.
        Assert.Equal(1, completedPrivatePrefixes);
        Assert.Equal(1, code);
        RequireNoState(train.Context, authenticated: true);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(train.Context.ReportPath));
        Assert.Equal("failed", report.RootElement.GetProperty("status").GetString());
        Assert.Equal(
            "allocation_failed",
            report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
        );
    }

    /// <summary>Each invalid finite-sequence shape is rejected before the native training loop.</summary>
    [Theory]
    [InlineData("empty", Label = "empty-sequence")]
    [InlineData("gap", Label = "ordinal-gap")]
    [InlineData("unpaired", Label = "unpaired-target")]
    [InlineData("short-ordinal", Label = "short-ordinal")]
    [InlineData("unknown-role", Label = "unknown-step-role")]
    [InlineData("missing-lineage", Label = "missing-initialization")]
    [InlineData("extra-output", Label = "no-intermediate-outputs")]
    [InlineData("missing-output", Label = "complete-final-state")]
    [InlineData("freeze-field", Label = "invalid-freeze-field")]
    public async Task ShouldPublishNoStateWhenTrainRolesAreInvalid(string mutation)
    {
        // Given: One otherwise complete sequence with a single explicit grammar/role contradiction.
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext train = new(source);
        Mutate(train.Context, mutation);

        // When: The actual executable admits the closed current train request.
        RunnerProcessParityTests.ProcessResult result = await train.Run();

        // Then: Typed usage is reported and no partial state, inline steps or success artifacts escape.
        Assert.True(result.ExitCode == 2, File.ReadAllText(train.Context.ReportPath));
        RequireNoState(train.Context);
    }

    private static void Mutate(ForwardOperationTestContext context, string mutation)
    {
        JsonArray inputs = context.Request["inputs"]!.AsArray();
        JsonNode input = inputs.Single(input => input!["name"]!.GetValue<string>() == "step_00000000_input")!;
        JsonNode target = inputs.Single(input => input!["name"]!.GetValue<string>() == "step_00000000_target")!;
        switch (mutation)
        {
            case "empty":
                inputs.Remove(input);
                inputs.Remove(target);
                break;
            case "gap":
                input["name"] = "step_00000001_input";
                target["name"] = "step_00000001_target";
                break;
            case "unpaired":
                inputs.Remove(target);
                break;
            case "short-ordinal":
                input["name"] = "step_0000000_input";
                break;
            case "unknown-role":
                input["name"] = "step_00000000_other";
                break;
            case "missing-lineage":
                inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == "initialization_record"));
                break;
            case "extra-output":
                context.DeclareOutput("gradient_snapshot");
                break;
            case "missing-output":
                context.Request["expected_outputs"]!.AsArray().RemoveAt(0);
                break;
            case "freeze-field":
                context.WriteArtifact(
                    "freeze_selection",
                    "{}"u8.ToArray(),
                    ProtocolConstants.ContractId,
                    "application/json"
                );
                break;
            default:
                throw new ArgumentException("Unknown grammar fixture.");
        }
    }

    /// <summary>
    /// A finite second target overflows its loss after the first private native step; no intermediate state is
    /// published.
    /// </summary>
    [Fact]
    public async Task ShouldDiscardPrivateStepsWhenLaterNumericalExecutionFails()
    {
        // Given: A separately verified successful first step and a second finite input whose MSE square overflows.
        using ApplyOptimizerTestContext source = new();
        using TrainStepOperationTestContext first = new(source);
        BackwardCacheTestContext.RequireSuccess(first.Context, await first.Run());
        using TrainOperationTestContext interrupted = new(source, 2);
        interrupted.SetTarget(1, [float.MaxValue, float.MaxValue, float.MaxValue, float.MaxValue]);
        using TrainOperationTestContext replay = new(source, 2);

        // When: The real train is interrupted by nonfinite arithmetic, then a fresh request replays valid sources.
        RunnerProcessParityTests.ProcessResult result = await interrupted.Run();
        BackwardCacheTestContext.RequireSuccess(replay.Context, await replay.Run());

        // Then: Failure has no adopted partial count/evidence, and replay begins from the original count and
        // generation.
        Assert.True(result.ExitCode == 3, File.ReadAllText(interrupted.Context.ReportPath));
        RequireNoState(interrupted.Context, authenticated: true);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(replay.Context.ReportPath));
        _ = TrainOperationTests.RequireTrainReport(report.RootElement, "0", "2", 2);
        source.Apply.RequireUnchangedInputs();
    }

    /// <summary>
    /// Create-once failure after every numerical step must still roll back all companion output publications.
    /// </summary>
    [Fact]
    public async Task ShouldPreserveExistingDestinationWhenFinalTrainPublicationConflicts()
    {
        // Given: Two valid steps and an existing final ledger destination.
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext train = new(source, 2);
        byte[] sentinel = [7, 31, 92];
        File.WriteAllBytes(train.Context.OutputPath("next_neuron_reset_ledger"), sentinel);

        // When: The actual process attempts its one complete final-state publication.
        RunnerProcessParityTests.ProcessResult result = await train.Run();

        // Then: The old destination survives and no intermediate or companion final state escapes.
        Assert.Equal(4, result.ExitCode);
        Assert.Equal(sentinel, File.ReadAllBytes(train.Context.OutputPath("next_neuron_reset_ledger")));
        RequireNoState(train.Context, "next_neuron_reset_ledger");
    }

    /// <summary>
    /// Real final-state bytes do not authorize continuation from a contradictory train transition chain.
    /// </summary>
    [Theory]
    [InlineData("generation-chain", Label = "broken-generation-chain")]
    [InlineData("source-identity", Label = "changed-step-target-identity")]
    public async Task ShouldRejectContinuationWhenTrainProducerStepsContradict(string mutation)
    {
        // Given: Two real completed steps and a consumer over their exact four-member final state.
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext first = new(source, 2);
        using TrainOperationTestContext next = new(source);
        BackwardCacheTestContext.RequireSuccess(first.Context, await first.Run());
        next.ContinueFrom(first.Context);
        JsonObject report = JsonNode.Parse(File.ReadAllBytes(first.Context.ReportPath))!.AsObject();
        JsonNode step = report["provenance"]!["train_steps"]![1]!;
        if (mutation == "generation-chain")
        {
            step["incoming_parameter_generation_id"] = new string('0', 64);
        }
        else
        {
            step["target_artifact_identity"]!["sha256"] = new string('0', 64);
        }

        next.Context.WriteArtifact(
            "parameter_state_report",
            ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(report)),
            ProtocolConstants.ContractId,
            "application/json"
        );

        // When: A later actual train authenticates that contradictory producer report before numerical work.
        RunnerProcessParityTests.ProcessResult result = await next.Run();

        // Then: Typed usage rejects the mismatch with no new state or claimed private steps.
        Assert.True(result.ExitCode == 2, File.ReadAllText(next.Context.ReportPath));
        RequireNoState(next.Context);
    }

    internal static void RequireSourceConfiguration(ForwardOperationTestContext context, bool authenticated)
    {
        OptimizerSourceConfigurationAssertions.Require(
            context.ReportPath,
            Path.Combine(context.DirectoryPath, "optimizer_state"),
            authenticated
        );
    }

    internal static void RequireNoState(
        ForwardOperationTestContext context,
        string? existing = null,
        bool authenticated = false
    )
    {
        context.RequireUnchangedInputs();
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        JsonElement provenance = report.RootElement.GetProperty("provenance");
        RequireSourceConfiguration(context, authenticated || existing is not null);
        Assert.Equal(JsonValueKind.Null, provenance.GetProperty("update_evidence").ValueKind);
        Assert.Empty(provenance.GetProperty("snapshots").EnumerateArray());
        Assert.Empty(provenance.GetProperty("train_steps").EnumerateArray());
        foreach (JsonNode? output in context.Request["expected_outputs"]!.AsArray())
        {
            string name = output!["name"]!.GetValue<string>();
            Assert.Equal(name == existing, File.Exists(context.OutputPath(name)));
        }
    }
}
