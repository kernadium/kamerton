using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.Train;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Admission;
using Kamerton.SnapshotArtifacts;
using Kamerton.TestSupport.Execution;
using Xunit;

namespace Kamerton.Optimized.Tests.TrainStep;

/// <summary>Executable state authentication, explicit deferred-role refusal and all-or-nothing publication.</summary>
public sealed class OptimizedTrainStepFailureTests
{
    /// <summary>Malformed requests and authenticated unrelated state never publish a partial training result.</summary>
    [Theory]
    [InlineData("missing-target", 2, Label = "required-target")]
    [InlineData("missing-output", 2, Label = "mandatory-gradient-output")]
    [InlineData("roles-before-digest", 2, Label = "invalid-role-precedes-stale-input")]
    [InlineData("loss", 2, Label = "missing-loss-identity")]
    [InlineData("freeze-duplicate", 2, Label = "duplicate-frozen-cohort")]
    [InlineData("freeze-field", 2, Label = "wrong-freeze-field-name")]
    [InlineData("freeze-range", 2, Label = "out-of-range-frozen-cohort")]
    [InlineData("freeze-malformed", 4, Label = "malformed-freeze-json")]
    [InlineData("freeze-whitespace", 4, Label = "noncanonical-freeze-json")]
    [InlineData("freeze-utf8", 4, Label = "malformed-freeze-utf8")]
    [InlineData("input-digest", 4, Label = "pre-dispatch-stale-input")]
    [InlineData("state-member", 4, Label = "descriptor-member-mismatch")]
    [InlineData("initialization", 4, Label = "foreign-initialization-record")]
    [InlineData("parameter-content", 2, Label = "unrelated-finite-parameter-bytes")]
    [InlineData("later-state", 2, Label = "missing-later-producer-authority")]
    [InlineData("frozen-state", 2, Label = "frozen-update-is-not-initial-state")]
    [InlineData("target-overflow", 3, Label = "strict-derived-loss-overflow")]
    public async Task ShouldLeaveEverySourceAndOutputUntouchedWhenTrainingAdmissionOrExecutionFails(
        string mutation,
        int expectedExit
    )
    {
        // Given: One explicit request, source identity, lineage, or strict arithmetic defect.
        using OptimizedTrainStepProcessContext context = new();
        Mutate(context, mutation);
        Dictionary<string, byte[]> before = context.Process.InputBytes();

        // When: The actual apphost attempts the authenticated training transaction.
        int exit = await context.Run();

        // Then: No numerical or state output escapes, and every original source byte survives.
        Assert.Equal(expectedExit, exit);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
        if (mutation != "input-digest")
        {
            Assert.True(File.Exists(context.Process.ReportPath));
            OptimizedTrainFailureTests.RequireSourceConfiguration(context.Process, mutation == "target-overflow");
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
            Assert.Equal(expectedExit, report.RootElement.GetProperty("exit_code").GetInt32());
            Assert.Equal(
                JsonValueKind.Null,
                report.RootElement.GetProperty("provenance").GetProperty("update_evidence").ValueKind
            );
        }
    }

    /// <summary>
    /// Missing source facts and separately gated variants are failures with a mandatory report, not fabricated success.
    /// </summary>
    [Theory]
    [InlineData("source", 1, "training_failed_after_admission", Label = "absent-source-context")]
    [InlineData("report", 4, "invalid_training_artifact", Label = "malformed-producer-report")]
    [InlineData("reset", 4, "invalid_optimizer_artifact", Label = "malformed-reset-history")]
    [InlineData("diagnostics", 1, "operation_not_implemented", Label = "deferred-diagnostic-capture")]
    public async Task ShouldReportExplicitFailureWhenRequiredImplementationAuthorityIsUnavailable(
        string variant,
        int expectedExit,
        string expectedReason
    )
    {
        // Given: A valid base transaction requesting an unimplemented role or lacking supplied build/source context.
        using OptimizedTrainStepProcessContext context = new();
        if (variant != "source")
        {
            string role =
                variant == "report" ? "parameter_state_report"
                : variant == "reset" ? "last_reset_event"
                : "diagnostic_capture_selection";
            context.WriteArtifact(role, "{}"u8.ToArray(), ProtocolConstants.ContractId);
            if (variant == "diagnostics")
            {
                context.Process.DeclareOutput("diagnostic_capture");
            }
        }

        Dictionary<string, string?> environment = OptimizedTrainStepProcessContext.SourceEnvironment;
        if (variant == "source")
        {
            environment[SnapshotSourceContext.CommitEnvironmentVariable] = null;
            environment[SnapshotSourceContext.TreeEnvironmentVariable] = null;
        }

        // When: The actual apphost reaches the explicit native/executable boundary.
        Assert.Equal(expectedExit, await context.Run(environment));

        // Then: Required failure evidence names the reached route only for unimplemented variants; nothing is activated
        // or published.
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        Assert.Equal(
            expectedExit == 4 ? "io_or_format_error" : "failed",
            report.RootElement.GetProperty("status").GetString()
        );
        JsonElement error = report.RootElement.GetProperty("error");
        OptimizedTrainFailureTests.RequireSourceConfiguration(context.Process, variant == "source");
        Assert.Equal(expectedReason, error.GetProperty("reason_code").GetString());
        if (variant == "diagnostics")
        {
            Assert.Equal("dotnet_optimized.train-step", error.GetProperty("reached_route").GetString());
        }

        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
    }

    /// <summary>A conflict on the last state member rolls back previously staged graph and state outputs.</summary>
    [Fact]
    public async Task ShouldPreserveExistingStateMemberWhenFinalPublicationConflicts()
    {
        // Given: A create-once collision after the other six destinations in declaration order.
        using OptimizedTrainStepProcessContext context = new();
        byte[] sentinel = [3, 7, 29];
        File.WriteAllBytes(context.Process.OutputPath("next_neuron_reset_ledger"), sentinel);

        // When: One complete private native result reaches atomic publication.
        Assert.Equal(4, await context.Run());

        // Then: Existing bytes survive, earlier outputs roll back, and the report claims no completed update.
        Assert.Equal(sentinel, File.ReadAllBytes(context.Process.OutputPath("next_neuron_reset_ledger")));
        OptimizedTrainFailureTests.RequireSourceConfiguration(context.Process, authenticated: true);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process, "next_neuron_reset_ledger");
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        Assert.Equal(
            JsonValueKind.Null,
            report.RootElement.GetProperty("provenance").GetProperty("update_evidence").ValueKind
        );
    }

    /// <summary>
    /// The optimizer transaction cannot substitute a scalar graph when the required SIMD mechanism is unavailable.
    /// </summary>
    [Fact]
    public async Task ShouldPublishCapabilityRefusalWhenActualTrainingRuntimeHasNoSimd()
    {
        // Given: A valid request run under an actual child runtime with hardware intrinsics disabled.
        using OptimizedTrainStepProcessContext context = new();

        // When: Its existing optimized kernel guard observes the unsupported execution mechanism.
        Assert.Equal(5, await context.Run(disableHardwareIntrinsics: true));

        // Then: No training outputs escape and the existing registered false predicate explains the refusal.
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        Assert.Equal(
            CapabilityRegistry.DotNetOptimizedVectorInstructionRoutePresent.PredicateId,
            report.RootElement.GetProperty("refusal").GetProperty("capability_predicate_id").GetString()
        );
        // Kernel capability admission refuses before the complete source-state authority join.
        OptimizedTrainFailureTests.RequireSourceConfiguration(context.Process, authenticated: false);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
    }

    /// <summary>
    /// After complete source admission, numerical capability refusal preserves the authenticated descriptor identity.
    /// </summary>
    [Fact]
    public void ShouldRetainSourceConfigurationWhenSimdFailureIsReportedAfterStateAdmission()
    {
        // Given: The same real state bytes and complete authority joins used by ordinary training.
        using OptimizedTrainStepProcessContext context = new();
        EngineRequest request = context.ParsedRequest;
        string path = Path.Combine(context.Process.DirectoryPath, "request.json");
        byte[] bytes = ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(context.Request));
        File.WriteAllBytes(path, bytes);
        ArtifactPath.AuthenticateInputs(path, request);
        OptimizedRunnerDispatchRequest dispatch = new(
            new RunnerInvocation("train-step", path, context.Process.ReportPath),
            request,
            ProtocolJson.CanonicalSha256(bytes),
            ArtifactPath.ResolveOutputPlan(path, context.Process.ReportPath, request),
            context.Configuration.ExecutionConfiguration
        );
        OptimizedTrainingState<float> admitted = OptimizedTrainingInputs.Resume<float>(dispatch, context.Configuration);
        Dictionary<string, byte[]> inputs = context.Process.InputBytes();

        // When: The post-admission failure boundary receives the numerical kernel's precise capability error.
        int exit = OptimizedTrainingReport.Failure(
            dispatch,
            new KernelException(KernelException.SimdUnavailable, "Unit boundary: numerical SIMD became unavailable."),
            numericalExecutionStarted: true,
            admitted.Snapshot.SourceConfigurationSha256
        );

        // Then: Honest refusal retains only authenticated source provenance and publishes no state.
        Assert.Equal(5, exit);
        OptimizedTrainFailureTests.RequireSourceConfiguration(context.Process, authenticated: true);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        Assert.Equal(
            CapabilityRegistry.DotNetOptimizedVectorInstructionRoutePresent.PredicateId,
            report.RootElement.GetProperty("refusal").GetProperty("capability_predicate_id").GetString()
        );
        Assert.False(report.RootElement.GetProperty("refusal").GetProperty("predicate_value").GetBoolean());
        OptimizedForwardOperationTests.RequireInputsUnchanged(inputs);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
    }

    private static void Mutate(OptimizedTrainStepProcessContext context, string mutation)
    {
        JsonArray inputs = context.Request["inputs"]!.AsArray();
        JsonArray outputs = context.Request["expected_outputs"]!.AsArray();
        switch (mutation)
        {
            case "missing-target":
                inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == "target"));
                break;
            case "missing-output":
                outputs.Remove(outputs.Single(output => output!["name"]!.GetValue<string>() == "gradient_snapshot"));
                break;
            case "roles-before-digest":
                outputs.Remove(outputs.Single(output => output!["name"]!.GetValue<string>() == "gradient_snapshot"));
                inputs.Single(input => input!["name"]!.GetValue<string>() == "input")!["sha256"] = new string('0', 64);
                break;
            case "loss":
                context.Request["configuration"]!["workload_configuration"]!["loss_identity"] = null;
                break;
            case "input-digest":
                inputs.Single(input => input!["name"]!.GetValue<string>() == "input")!["sha256"] = new string('0', 64);
                break;
            case "target-overflow":
                context.Process.WritePack(
                    "target",
                    [
                        OptimizedForwardProcessContext.Floating(
                            "target",
                            [2, 2],
                            [float.MaxValue, float.MaxValue, float.MaxValue, float.MaxValue]
                        ),
                    ]
                );
                break;
            default:
                MutateState(context, mutation);
                break;
        }
    }

    private static void MutateState(OptimizedTrainStepProcessContext context, string mutation)
    {
        if (mutation.StartsWith("freeze-", StringComparison.Ordinal))
        {
            MutateFreeze(context, mutation);
            return;
        }

        if (mutation == "initialization")
        {
            OptimizedExecution<float> foreign = OptimizedExecutionTestContext.InitializedTraining<float>(
                context.Model,
                ExecutionConfigurations.Float32Route,
                context.Optimizer,
                seed: 0x456UL
            );
            context.WriteArtifact(
                "initialization_record",
                InitializationRecordCodec.Encode(foreign.InitializationRecord!),
                "kamerton:initialization:1.0"
            );
            return;
        }

        if (mutation == "parameter-content")
        {
            context.Process.WritePack(
                "parameters",
                [
                    .. context.Source.Snapshot.Parameters.Select(pair =>
                        OptimizedForwardProcessContext.Floating(
                            pair.Key,
                            [.. pair.Value.Shape.Dimensions],
                            [.. pair.Value.Values.ToArray().Select(value => value + 1.0F)]
                        )
                    ),
                ]
            );
            return;
        }

        int count = checked((int)OptimizerCohortLayout.Create(ParameterShapePlan.Create(context.Model)).CohortCount);
        string[] frozen =
            mutation == "frozen-state"
                ? [.. Enumerable.Range(0, count).Select(value => value.ToString(CultureInfo.InvariantCulture))]
                : [];
        _ = context.Source.TrainStep(
            context.Configuration.WorkloadConfiguration!,
            context.Input<float>(),
            context.Target<float>(),
            "prior",
            frozen
        );
        if (mutation == "state-member")
        {
            using OptimizedExecutionCheckpoint checkpoint = context.Source.DumpState();
            context.WriteArtifact(
                "optimizer_state_tensorpack",
                PersistedExecutionInputs.ReadMember(checkpoint.OpenOptimizerState),
                OptimizedForwardRequest.TensorPackContract
            );
        }
        else
        {
            context.WriteState(context.Source);
        }
    }

    private static void MutateFreeze(OptimizedTrainStepProcessContext context, string mutation)
    {
        string text = mutation switch
        {
            "freeze-duplicate" => "{\"frozen_cohort_ordinals\":[\"0\",\"0\"]}",
            "freeze-field" => "{\"frozen_update_cohort_ordinals\":[]}",
            "freeze-range" => "{\"frozen_cohort_ordinals\":[\"999999\"]}",
            "freeze-whitespace" => "{\"frozen_cohort_ordinals\": []}",
            _ => "{",
        };
        byte[] bytes = mutation == "freeze-utf8" ? [0xFF] : System.Text.Encoding.UTF8.GetBytes(text);
        context.WriteArtifact("freeze_selection", bytes, ProtocolConstants.ContractId);
    }
}
