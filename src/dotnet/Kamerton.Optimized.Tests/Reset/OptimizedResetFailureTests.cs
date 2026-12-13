using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.Train;
using Kamerton.Optimized.Tests.TrainStep;
using Kamerton.TestSupport.Execution;
using Xunit;

namespace Kamerton.Optimized.Tests.Reset;

/// <summary>Executable reset role, initial-state authority and atomic publication refusal.</summary>
public sealed class OptimizedResetFailureTests
{
    /// <summary>
    /// Incomplete roles, unrelated state and missing initial authority never produce reset material or state.
    /// </summary>
    [Theory]
    [InlineData("missing-input", 2, Label = "required-selection")]
    [InlineData("missing-output", 2, Label = "mandatory-event")]
    [InlineData("workload", 2, Label = "nonnull-workload")]
    [InlineData("optimizer", 2, Label = "missing-optimizer")]
    [InlineData("output-contract", 2, Label = "event-is-not-tensorpack")]
    [InlineData("caller-event", 2, Label = "event-not-caller-input")]
    [InlineData("input-digest", 4, Label = "stale-selection-digest")]
    [InlineData("state-member", 4, Label = "descriptor-member-mismatch")]
    [InlineData("initialization", 4, Label = "foreign-initialization")]
    [InlineData("later-state", 2, Label = "missing-producer-report")]
    public async Task ShouldLeaveStateUntouchedWhenResetRequestOrStateAuthorityIsInvalid(
        string mutation,
        int expectedExit
    )
    {
        // Given: One malformed role/configuration or authenticated state-lineage defect.
        using OptimizedResetProcessContext context = new();
        Mutate(context, mutation);
        Dictionary<string, byte[]> before = context.Process.InputBytes();

        // When: The actual apphost admits the ordinary reset action.
        Assert.Equal(expectedExit, await context.State.Run());

        // Then: No output survives and the original bytes remain unchanged, with report after dispatch admission only.
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
        if (mutation != "input-digest")
        {
            OptimizedResetSelectionTests.RequireFailure(context, expectedExit);
            OptimizedTrainFailureTests.RequireSourceConfiguration(context.Process, authenticated: false);
        }
    }

    /// <summary>A create-once collision on the final event rolls back every previously staged state output.</summary>
    [Fact]
    public async Task ShouldRollBackAllStateWhenNeuronResetEventPublicationConflicts()
    {
        // Given: A sentinel at the fifth and final destination of a valid reset.
        using OptimizedResetProcessContext context = new();
        byte[] sentinel = [7, 3, 11];
        File.WriteAllBytes(context.Process.OutputPath("neuron_reset_event"), sentinel);
        Dictionary<string, byte[]> before = context.Process.InputBytes();

        // When: Actual reset materialization succeeds privately but publication fails.
        Assert.Equal(4, await context.State.Run());

        // Then: No earlier output survives and the preexisting event and all source state remain untouched.
        Assert.Equal(sentinel, File.ReadAllBytes(context.Process.OutputPath("neuron_reset_event")));
        OptimizedTrainFailureTests.RequireSourceConfiguration(context.Process, authenticated: true);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process, "neuron_reset_event");
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Process.ReportPath));
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.Equal(
            "invalid_reset_artifact",
            report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
        );
    }

    /// <summary>Malformed authenticated state/report payloads refuse before reset materialization.</summary>
    [Theory]
    [InlineData("parameter_state_report", Label = "producer-report")]
    [InlineData("last_reset_event", Label = "retained-history")]
    public async Task ShouldRefuseStateWhenReportOrRetainedHistoryIsMalformed(string role)
    {
        // Given: A recognized role with the correct protocol JSON identity, not an unknown or invented role.
        using OptimizedResetProcessContext context = new();
        context.State.WriteArtifact(role, "{}"u8.ToArray(), ProtocolConstants.ContractId);

        // When: The ordinary process authenticates and decodes the supplied state role.
        Assert.Equal(4, await context.State.Run());

        // Then: Format failure publishes no reset or state member.
        OptimizedResetSelectionTests.RequireFailure(context, 4);
        OptimizedTrainFailureTests.RequireSourceConfiguration(context.Process, authenticated: false);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Process);
    }

    /// <summary>
    /// A produced reset report/event advances a second reset without replaying its historical action.
    /// </summary>
    [Fact]
    public async Task ShouldContinueResetLineageWhenLaterResetSuppliesActualPublishedStateAndReport()
    {
        // Given: An actual completed reset with all published state, event and producer-report bytes carried into a
        // second process.
        using OptimizedResetProcessContext first = new();
        using OptimizedResetProcessContext later = new();
        Assert.Equal(0, await first.State.Run());
        using JsonDocument published = JsonDocument.Parse(File.ReadAllBytes(first.Process.ReportPath));
        foreach (JsonElement artifact in published.RootElement.GetProperty("outputs").EnumerateArray())
        {
            string output = artifact.GetProperty("name").GetString()!;
            string input = output == "neuron_reset_event" ? "last_reset_event" : output[5..];
            later.State.WriteArtifact(
                input,
                File.ReadAllBytes(first.Process.OutputPath(output)),
                artifact.GetProperty("contract_id").GetString()!
            );
        }

        later.State.WriteArtifact(
            "parameter_state_report",
            File.ReadAllBytes(first.Process.ReportPath),
            ProtocolConstants.ContractId
        );
        Dictionary<string, byte[]> before = later.Process.InputBytes();

        // When: A second actual reset request supplies the exact producer report and retained event.
        Assert.Equal(0, await later.State.Run());

        // Then: The second event advances from the first generation and existing history remains untouched.
        using JsonDocument previous = JsonDocument.Parse(
            File.ReadAllBytes(first.Process.OutputPath("neuron_reset_event"))
        );
        using JsonDocument current = JsonDocument.Parse(
            File.ReadAllBytes(later.Process.OutputPath("neuron_reset_event"))
        );
        Assert.Equal(
            previous.RootElement.GetProperty("post_parameter_generation_id").GetString(),
            current.RootElement.GetProperty("pre_parameter_generation_id").GetString()
        );
        Assert.NotEqual(
            current.RootElement.GetProperty("pre_parameter_generation_id").GetString(),
            current.RootElement.GetProperty("post_parameter_generation_id").GetString()
        );
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
    }

    private static void Mutate(OptimizedResetProcessContext context, string mutation)
    {
        JsonArray inputs = context.Request["inputs"]!.AsArray();
        JsonArray outputs = context.Request["expected_outputs"]!.AsArray();
        switch (mutation)
        {
            case "missing-input":
                inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == "reset_selection"));
                break;
            case "missing-output":
                outputs.Remove(outputs.Single(output => output!["name"]!.GetValue<string>() == "neuron_reset_event"));
                break;
            case "workload":
                context.Request["configuration"] = JsonNode.Parse(
                    ConfigurationCodec.Serialize(context.State.Configuration)
                );
                break;
            case "optimizer":
                context.Request["configuration"]!["optimizer_configuration"] = null;
                break;
            case "output-contract":
                outputs.Last()!["contract_id"] = OptimizedForwardRequest.TensorPackContract;
                break;
            case "caller-event":
                context.State.WriteArtifact("neuron_reset_event", "{}"u8.ToArray(), ProtocolConstants.ContractId);
                break;
            case "input-digest":
                inputs.Single(input => input!["name"]!.GetValue<string>() == "reset_selection")!["sha256"] = new string(
                    '0',
                    64
                );
                break;
            default:
                MutateState(context, mutation);
                break;
        }
    }

    private static void MutateState(OptimizedResetProcessContext context, string mutation)
    {
        OptimizedTrainStepProcessContext state = context.State;
        if (mutation == "initialization")
        {
            OptimizedExecution<float> foreign = OptimizedExecutionTestContext.InitializedTraining<float>(
                state.Model,
                ExecutionConfigurations.Float32Route,
                state.Optimizer,
                seed: 0x456UL
            );
            state.WriteArtifact(
                "initialization_record",
                InitializationRecordCodec.Encode(foreign.InitializationRecord!),
                "kamerton:initialization:1.0"
            );
            return;
        }

        _ = state.Source.TrainStep(
            state.Configuration.WorkloadConfiguration!,
            state.Input<float>(),
            state.Target<float>(),
            "prior"
        );
        if (mutation == "state-member")
        {
            using OptimizedExecutionCheckpoint checkpoint = state.Source.DumpState();
            state.WriteArtifact(
                "optimizer_state_tensorpack",
                PersistedExecutionInputs.ReadMember(checkpoint.OpenOptimizerState),
                OptimizedForwardRequest.TensorPackContract
            );
        }
        else
        {
            state.WriteState(state.Source);
        }
    }
}
