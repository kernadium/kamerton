using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Runner;
using Kamerton.Educational.Tests.Train;
using Xunit;

namespace Kamerton.Educational.Tests.Reset;

/// <summary>Real reset refusal controls preserve input owners and publish no event or partial state.</summary>
public sealed class ResetOperationFailureTests
{
    /// <summary>
    /// Canonical byte admission leaves reset, freeze and diagnostic field semantics with their callers.
    /// </summary>
    [Theory]
    [InlineData("{\"selected_coordinates\":[]}", Label = "reset-byte-envelope-only")]
    [InlineData("{\"signal_groups\":[\"output_gradient\"]}", Label = "diagnostic-byte-envelope-only")]
    public void ShouldPreserveSelectionBytesWhenEncodingAndCanonicalFormAreExact(string selection)
    {
        // Given: Canonical JSON bytes, without any claim that their semantic selection is admitted.
        byte[] payload = Encoding.UTF8.GetBytes(selection);
        // When: The educational wrapper applies the shared strict byte mechanics.
        byte[] canonical = RequestSelectionJson.CanonicalBytes(payload);
        // Then: It returns identical bytes; engine-local field and coordinate checks still follow.
        Assert.Equal(payload, canonical);
    }

    /// <summary>
    /// Strict UTF8 precedes JSON canonicalization, preserving the educational wrapper's exact diagnostics.
    /// </summary>
    [Theory]
    [InlineData("utf8", Label = "invalid-utf8")]
    [InlineData("utf8-json", Label = "encoding-before-json")]
    [InlineData("noncanonical", Label = "noncanonical-json")]
    public void ShouldPreserveEncodingFailureWhenEducationalSelectionBytesAreRejected(string mutation)
    {
        // Given: One byte-encoding defect or a valid JSON value with noncanonical whitespace.
        byte[] payload = mutation switch
        {
            "utf8" => [0xFF],
            "utf8-json" => [0x7B, 0xFF],
            _ => Encoding.UTF8.GetBytes("{ \"selected_coordinates\":[]}"),
        };
        // When: Byte admission runs before semantic selection decoding.
        JsonException error = Assert.Throws<JsonException>(() => RequestSelectionJson.CanonicalBytes(payload));
        // Then: Exact messages and the original decoder failure remain observable to the caller.
        if (mutation == "noncanonical")
        {
            Assert.Equal("Request selection must use exact RFC 8785 bytes.", error.Message);
            Assert.Null(error.InnerException);
        }
        else
        {
            Assert.Equal("Request selection must contain strict UTF-8 bytes.", error.Message);
            Assert.IsType<DecoderFallbackException>(error.InnerException);
        }
    }

    /// <summary>Closed roles and exact selection/lineage bytes admit no implied reset authority.</summary>
    [Theory]
    [InlineData("missing-initialization", 2, Label = "required-initialization")]
    [InlineData("extra-input", 2, Label = "no-gradient-input")]
    [InlineData("missing-event-output", 2, Label = "complete-output-transaction")]
    [InlineData("batch", 2, Label = "no-batch-reset")]
    [InlineData("empty", 2, Label = "nonempty-selection")]
    [InlineData("order", 2, Label = "ascending-unique-coordinates")]
    [InlineData("range", 2, Label = "bounded-coordinates")]
    [InlineData("spelling", 2, Label = "canonical-coordinate-string")]
    [InlineData("unknown", 2, Label = "closed-selection-fields")]
    [InlineData("noncanonical", 4, Label = "exact-selection-json-bytes")]
    [InlineData("lineage", 4, Label = "authenticated-initialization-root")]
    public async Task ShouldPublishNoResetWhenAnInputContradictsItsDeclaredContract(string mutation, int expectedExit)
    {
        // Given: Initialized state with one exact request, leaf or lineage contradiction.
        using ApplyOptimizerTestContext source = new();
        using ResetOperationTestContext reset = new(source);
        JsonArray inputs = reset.Context.Request["inputs"]!.AsArray();
        switch (mutation)
        {
            case "missing-initialization":
                inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == "initialization_record"));
                break;
            case "extra-input":
                reset.Context.WriteArtifact("gradient_snapshot", [1], ProtocolConstants.ContractId, "application/json");
                break;
            case "missing-event-output":
                reset.Context.Request["expected_outputs"]!.AsArray().RemoveAt(4);
                break;
            case "batch":
                reset.Context.Request["configuration"]!["workload_configuration"] = source.Apply.Request[
                    "configuration"
                ]!["workload_configuration"]!.DeepClone();
                break;
            case "noncanonical":
                reset.Context.WriteArtifact(
                    "reset_selection",
                    Encoding.UTF8.GetBytes("{\"selected_coordinates\":[]}\n"),
                    ProtocolConstants.ContractId,
                    "application/json"
                );
                break;
            case "lineage":
                reset.MutateJson("initialization_record", value => value["parameter_seed"] = "0x0000000000000124");
                break;
            default:
                MutateSelection(reset, mutation);
                break;
        }

        // When: The actual reset process admits sources before materialization.
        RunnerProcessParityTests.ProcessResult result = await reset.Run();

        // Then: Failure is explicit and no produced state/event or input mutation escapes.
        Assert.True(expectedExit == result.ExitCode, File.ReadAllText(reset.Context.ReportPath));
        RequireNoReset(reset.Context);
    }

    private static void MutateSelection(ResetOperationTestContext reset, string mutation)
    {
        reset.WriteSelection(
            mutation switch
            {
                "empty" => "{\"selected_coordinates\":[]}",
                "order" =>
                    "{\"selected_coordinates\":[{\"block_number\":\"0\",\"intermediate_index\":\"1\"},{\"block_number\":\"0\",\"intermediate_index\":\"0\"}]}",
                "range" => "{\"selected_coordinates\":[{\"block_number\":\"2\",\"intermediate_index\":\"0\"}]}",
                "spelling" => "{\"selected_coordinates\":[{\"block_number\":\"00\",\"intermediate_index\":\"0\"}]}",
                "unknown" => "{\"selected_coordinates\":[],\"policy\":null}",
                _ => throw new ArgumentOutOfRangeException(nameof(mutation)),
            }
        );
    }

    /// <summary>
    /// Later frozen state requires an actual complete producer join, even when its parameter bytes equal
    /// initialization.
    /// </summary>
    [Theory]
    [InlineData("missing-authority", 2, Label = "later-state-is-not-initial")]
    [InlineData("state-member", 2, Label = "all-four-state-members-bind")]
    [InlineData("generation", 2, Label = "producer-generation-equals-descriptor")]
    public async Task ShouldRefuseLaterStateWhenItsProducerAuthorityDoesNotAuthenticate(
        string mutation,
        int expectedExit
    )
    {
        // Given: One actual all-frozen update and a separate reset invocation consuming its exact next-state members.
        using ApplyOptimizerTestContext first = new();
        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(ParameterShapePlan.Create(first.Model));
        first.WriteFreeze([
            .. Enumerable
                .Range(0, checked((int)layout.CohortCount))
                .Select(value => value.ToString(CultureInfo.InvariantCulture)),
        ]);
        await first.Prepare();
        BackwardCacheTestContext.RequireSuccess(first.Apply, await first.Run());
        Assert.Equal(
            File.ReadAllBytes(Path.Combine(first.Apply.DirectoryPath, "parameters")),
            File.ReadAllBytes(first.Apply.OutputPath("next_parameters"))
        );
        using ApplyOptimizerTestContext next = new();
        next.ContinueFrom(first);
        using ResetOperationTestContext reset = new(next);
        if (mutation == "missing-authority")
        {
            JsonArray inputs = reset.Context.Request["inputs"]!.AsArray();
            inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == "parameter_state_report"));
        }
        else
        {
            reset.MutateJson("parameter_state_report", report =>
            {
                if (mutation == "state-member")
                {
                    report["outputs"]!
                        .AsArray()
                        .Single(output => output!["name"]!.GetValue<string>() == "next_optimizer_state_tensorpack")![
                        "sha256"
                    ] = new string('0', 64);
                }
                else
                {
                    report["provenance"]!["update_evidence"]!["after"]!["parameter_generation_id"] = new string(
                        '0',
                        64
                    );
                }
            });
        }

        // When: Reset attempts to adopt a later parameter generation from this contradictory report.
        RunnerProcessParityTests.ProcessResult result = await reset.Run();

        // Then: No fallback to initial fingerprint authority, no reset, and no overwritten input state.
        Assert.Equal(expectedExit, result.ExitCode);
        RequireNoReset(reset.Context);
    }

    /// <summary>
    /// A final event collision rolls back the entire state publication without replacing existing bytes.
    /// </summary>
    [Fact]
    public async Task ShouldPreserveExistingEventAndAllInputsWhenResetPublicationConflicts()
    {
        // Given: Valid initialized state and an existing event output destination.
        using ApplyOptimizerTestContext source = new();
        using ResetOperationTestContext reset = new(source);
        byte[] sentinel = [0x12, 0x34];
        File.WriteAllBytes(reset.Context.OutputPath("neuron_reset_event"), sentinel);

        // When: Native reset succeeds privately but the create-once publication cannot commit.
        RunnerProcessParityTests.ProcessResult result = await reset.Run();

        // Then: The sentinel survives and no next-state member is visible.
        Assert.Equal(4, result.ExitCode);
        Assert.Equal(sentinel, File.ReadAllBytes(reset.Context.OutputPath("neuron_reset_event")));
        RequireNoReset(reset.Context, "neuron_reset_event");
    }

    private static void RequireNoReset(ForwardOperationTestContext context, string? existing = null)
    {
        context.RequireUnchangedInputs();
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.ReportPath));
        TrainOperationFailureTests.RequireSourceConfiguration(context, existing is not null);
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.Equal(
            JsonValueKind.Null,
            report.RootElement.GetProperty("provenance").GetProperty("update_evidence").ValueKind
        );
        foreach (
            string role in new[]
            {
                "next_parameters",
                "next_optimizer_state",
                "next_optimizer_state_tensorpack",
                "next_neuron_reset_ledger",
                "neuron_reset_event",
            }
        )
        {
            if (role != existing)
            {
                Assert.False(File.Exists(context.OutputPath(role)));
            }
        }
    }

    /// <summary>
    /// A genuine prior reset report does not excuse a contradictory event, ledger or initialization reference.
    /// </summary>
    [Theory]
    [InlineData("missing-event", 4, Label = "retained-event-required-for-nonempty-ledger")]
    [InlineData("event-ledger", 4, Label = "historical-event-current-ledger-join")]
    [InlineData("event-material", 2, Label = "direct-reset-material-matches-current-parameters")]
    [InlineData("report-event", 2, Label = "produced-event-reference")]
    [InlineData("report-ledger", 2, Label = "produced-ledger-reference")]
    [InlineData("report-initialization", 2, Label = "produced-initialization-lineage")]
    [InlineData("report-action", 2, Label = "producer-request-action")]
    public async Task ShouldRejectResetHistoryWhenActualProducerBindingsContradict(string mutation, int expectedExit)
    {
        // Given: One actual reset, followed by a separate reset request using its produced state, event and report.
        using ApplyOptimizerTestContext source = new();
        using ResetOperationTestContext first = new(source);
        BackwardCacheTestContext.RequireSuccess(first.Context, await first.Run());
        source.ContinueFromReset(first.Context);
        using ResetOperationTestContext next = new(source);
        if (mutation == "missing-event")
        {
            JsonArray inputs = next.Context.Request["inputs"]!.AsArray();
            inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == "last_reset_event"));
        }
        else if (mutation == "event-ledger")
        {
            next.MutateJson("last_reset_event", value =>
                value["post_neuron_reset_generation_ledger_sha256"] = new string('0', 64)
            );
        }
        else if (mutation == "event-material")
        {
            next.MutateJson("last_reset_event", value =>
                value["selected_slices"]![0]!["reset_slice_sha256"]!["up_projection_row"] = new string('0', 64)
            );
            JsonNode changedEvent = next.Context.Request["inputs"]!
                .AsArray()
                .Single(input => input!["name"]!.GetValue<string>() == "last_reset_event")!;
            next.MutateJson("parameter_state_report", report =>
            {
                JsonNode reference = report["outputs"]!
                    .AsArray()
                    .Single(output => output!["name"]!.GetValue<string>() == "neuron_reset_event")!;
                reference["sha256"] = changedEvent["sha256"]!.DeepClone();
                reference["byte_count"] = changedEvent["byte_count"]!.DeepClone();
            });
        }
        else if (mutation == "report-action")
        {
            next.MutateJson("parameter_state_report", report => report["request_sha256"] = new string('0', 64));
        }
        else
        {
            next.MutateJson("parameter_state_report", report =>
            {
                string side = mutation == "report-initialization" ? "inputs" : "outputs";
                string role = mutation switch
                {
                    "report-event" => "neuron_reset_event",
                    "report-ledger" => "next_neuron_reset_ledger",
                    _ => "initialization_record",
                };
                report[side]!.AsArray().Single(artifact => artifact!["name"]!.GetValue<string>() == role)!["sha256"] =
                    new string('0', 64);
            });
        }

        // When: A later reset attempts to admit this exact contradictory historical binding.
        RunnerProcessParityTests.ProcessResult result = await next.Run();

        // Then: No action replay or replacement lineage is attempted and all sources remain unchanged.
        Assert.Equal(expectedExit, result.ExitCode);
        if (mutation == "event-material")
        {
            Assert.Contains(
                "Direct reset event material does not match",
                File.ReadAllText(next.Context.ReportPath),
                StringComparison.Ordinal
            );
        }
        if (mutation == "report-action")
        {
            Assert.Contains(
                "Reset producer does not bind the event's action",
                File.ReadAllText(next.Context.ReportPath),
                StringComparison.Ordinal
            );
        }
        RequireNoReset(next.Context);
    }
}
