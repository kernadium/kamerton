using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Tests.Runner;
using Kamerton.Educational.Tests.Train;
using Kamerton.RunnerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.ApplyOptimizer;

/// <summary>
/// Explicit role, persisted-lineage, snapshot and create-once failure controls over the actual executable.
/// </summary>
public sealed class ApplyOptimizerFailureTests
{
    /// <summary>Freeze wire extraction retains exactly one named array, including duplicate-field refusal.</summary>
    [Theory]
    [InlineData("null", Label = "null-root")]
    [InlineData("[]", Label = "array-root")]
    [InlineData("{}", Label = "missing-field")]
    [InlineData("{\"update_cohort_ordinals\":[]}", Label = "wrong-field-name")]
    [InlineData("{\"frozen_cohort_ordinals\":null}", Label = "non-array-field")]
    [InlineData("{\"frozen_cohort_ordinals\":[],\"extra\":[]}", Label = "extra-field")]
    [InlineData("{\"frozen_cohort_ordinals\":[],\"frozen_cohort_ordinals\":[]}", Label = "duplicate-field")]
    public void ShouldKeepClosedShapeFailureWhenFreezeJsonHasInvalidFields(string selectionJson)
    {
        // Given: Parsed JSON with one explicit closed-shape defect, without native ordinal admission.
        using JsonDocument document = JsonDocument.Parse(selectionJson);
        // When: The shared wire extractor inspects root kind, property count, field and array kind in order.
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            RunnerRequestMechanics.ReadFrozenCohortOrdinals(document.RootElement)
        );
        // Then: The original shape explanation remains unchanged and is not a wrapped optimizer error.
        Assert.Equal("Freeze selection requires exactly frozen_cohort_ordinals as an array.", error.Message);
        Assert.Null(error.InnerException);
    }

    /// <summary>Every non-string JSON element is rejected without coercing an ordinal spelling.</summary>
    [Theory]
    [InlineData("null", Label = "null-element")]
    [InlineData("true", Label = "boolean-element")]
    [InlineData("1", Label = "numeric-element")]
    [InlineData("[]", Label = "array-element")]
    [InlineData("{}", Label = "object-element")]
    public void ShouldKeepStringFailureWhenFreezeArrayContainsNonString(string elementJson)
    {
        // Given: The closed field contains one non-string value of the selected JSON kind.
        using JsonDocument document = JsonDocument.Parse("{\"frozen_cohort_ordinals\":[" + elementJson + "]}");
        // When: Wire extraction reaches that actual array element.
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            RunnerRequestMechanics.ReadFrozenCohortOrdinals(document.RootElement)
        );
        // Then: The unchanged element-type failure precedes any native grammar, bounds or sorting check.
        Assert.Equal("Frozen cohort ordinals must be strings.", error.Message);
    }

    /// <summary>
    /// Wire extraction preserves supplied strings and order while native admission remains engine-owned.
    /// </summary>
    [Fact]
    public void ShouldRetainOriginalStringsWhenFreezeDocumentIsDisposedAfterExtraction()
    {
        // Given: String values that include descending, duplicate and noncanonical native ordinals.
        string[] extracted;
        using (
            JsonDocument document = JsonDocument.Parse("{\"frozen_cohort_ordinals\":[\"10\",\"2\",\"2\",\"01\",\"\"]}")
        )
        {
            // When: The wire helper copies strings before its caller's document is disposed.
            extracted = RunnerRequestMechanics.ReadFrozenCohortOrdinals(document.RootElement);
        }
        // Then: No coercion, sorting or native validation was introduced by the wire-only extraction.
        string[] expected = ["10", "2", "2", "01", ""];
        Assert.Equal(expected, extracted);
    }

    /// <summary>An empty wire selection remains an empty request rather than an invented frozen ordinal.</summary>
    [Fact]
    public void ShouldReturnNoOrdinalsWhenFreezeArrayIsEmpty()
    {
        // Given: Exactly the closed freeze field with an empty array.
        using JsonDocument document = JsonDocument.Parse("{\"frozen_cohort_ordinals\":[]}");
        // When: The wire helper extracts that request-local selection.
        string[] extracted = RunnerRequestMechanics.ReadFrozenCohortOrdinals(document.RootElement);
        // Then: The independent native owner still receives its original empty-selection input.
        Assert.Empty(extracted);
    }

    /// <summary>
    /// Educational native ordinal failure retains its original outer explanation and optimizer cause.
    /// </summary>
    [Fact]
    public void ShouldKeepEducationalCauseWhenFreezeOrdinalGrammarIsInvalid()
    {
        // Given: Canonical JSON and a finite admitted model, but a leading-zero native ordinal.
        byte[] payload = "{\"frozen_cohort_ordinals\":[\"01\"]}"u8.ToArray();
        ModelConfiguration model = new(2, 2, 3, 1, 2, true, 1.0E-6);
        // When: The unchanged educational wrapper performs native layout and ordinal admission.
        ArgumentException error = Assert.Throws<ArgumentException>(() => OptimizerFreezeSelection.Read(payload, model));
        // Then: Wire extraction has not replaced the engine's existing domain error or its original cause.
        Assert.Equal("Freeze selection is invalid for the admitted parameter plan.", error.Message);
        Assert.Equal(
            "Freeze cohort ordinals must be canonical unsigned-decimal strings.",
            Assert.IsType<OptimizerException>(error.InnerException).Message
        );
    }

    /// <summary>Failed source admission cannot claim an update or publish any member of the next state.</summary>
    [Theory]
    [InlineData("missing-initialization", 2, Label = "required-initialization-role")]
    [InlineData("extra-input", 2, Label = "extra-input-role")]
    [InlineData("missing-output", 2, Label = "missing-state-output")]
    [InlineData("wrong-media", 2, Label = "wrong-state-media")]
    [InlineData("freeze-alias", 2, Label = "no-freeze-alias")]
    [InlineData("freeze-missing", 2, Label = "missing-freeze-field")]
    [InlineData("freeze-type", 2, Label = "numeric-freeze-ordinal")]
    [InlineData("freeze-order", 2, Label = "unordered-freeze")]
    [InlineData("freeze-canonical", 4, Label = "noncanonical-freeze")]
    [InlineData("freeze-utf8", 4, Label = "invalid-utf8-freeze")]
    [InlineData("initialization-lineage", 4, Label = "changed-initialization-record")]
    [InlineData("state-join", 4, Label = "state-payload-descriptor-join")]
    [InlineData("producer-status", 2, Label = "well-formed-failed-producer")]
    [InlineData("producer-parameters", 2, Label = "contradictory-producer-parameters")]
    [InlineData("producer-target", 2, Label = "contradictory-producer-target")]
    [InlineData("configuration", 2, Label = "complete-configuration-join")]
    [InlineData("generation", 2, Label = "stale-gradient-generation")]
    [InlineData("fingerprint", 2, Label = "gradient-parameter-fingerprint")]
    [InlineData("inventory", 2, Label = "gradient-physical-inventory")]
    [InlineData("missing-reset", 4, Label = "required-last-reset-event")]
    public async Task ShouldPublishNoNextStateWhenAnAuthenticatedInputCannotBeAdmitted(
        string mutation,
        int expectedExit
    )
    {
        // Given: One fixed request, lineage or producer contradiction; edited bytes retain their actual outer identity.
        using ApplyOptimizerTestContext context = new(reset: mutation == "missing-reset");
        await context.Prepare();
        Mutate(context, mutation);

        // When: The actual process authenticates sources before importing any gradients for numerical application.
        RunnerProcessParityTests.ProcessResult result = await context.Run();

        // Then: Exact failure classification, no claimed transition, no next-state artifacts, and no changed source
        // bytes.
        Assert.True(
            expectedExit == result.ExitCode,
            $"Expected {expectedExit}, observed {result.ExitCode}: "
                + (
                    File.Exists(context.Apply.ReportPath)
                        ? File.ReadAllText(context.Apply.ReportPath)
                        : result.StandardError
                )
        );
        RequireNoUpdate(context);
    }

    /// <summary>Late publication collision never leaves a partially visible four-member state.</summary>
    [Fact]
    public async Task ShouldPreserveAllInputsAndExistingOutputWhenStatePublicationConflicts()
    {
        // Given: A valid numerical request with an existing final ledger destination.
        using ApplyOptimizerTestContext context = new();
        await context.Prepare();
        byte[] sentinel = [0x12, 0x34];
        File.WriteAllBytes(context.Apply.OutputPath("next_neuron_reset_ledger"), sentinel);

        // When: The actual process attempts its create-once state transaction.
        RunnerProcessParityTests.ProcessResult result = await context.Run();

        // Then: The existing bytes survive and no other next-state member escapes.
        Assert.Equal(4, result.ExitCode);
        Assert.Equal(sentinel, File.ReadAllBytes(context.Apply.OutputPath("next_neuron_reset_ledger")));
        RequireNoUpdate(context, "next_neuron_reset_ledger");
    }

    private static void Mutate(ApplyOptimizerTestContext context, string mutation)
    {
        if (mutation.StartsWith("freeze-", StringComparison.Ordinal))
        {
            MutateFreeze(context, mutation);
            return;
        }

        JsonArray inputs = context.Apply.Request["inputs"]!.AsArray();
        switch (mutation)
        {
            case "missing-initialization":
                Remove("initialization_record");
                break;
            case "missing-reset":
                Remove("last_reset_event");
                break;
            case "extra-input":
                context.Apply.WriteArtifact("input", [1], ProtocolConstants.ContractId, "application/json");
                break;
            case "missing-output":
                context.Apply.Request["expected_outputs"]!.AsArray().RemoveAt(0);
                break;
            case "wrong-media":
                inputs.Single(input => input!["name"]!.GetValue<string>() == "optimizer_state")!["media_type"] =
                    "text/plain";
                break;
            case "initialization-lineage":
                context.MutateJson("initialization_record", value => value["parameter_seed"] = "0x0000000000000124");
                break;
            case "state-join":
                context.Apply.WriteArtifact(
                    "optimizer_state_tensorpack",
                    [1],
                    "kamerton:tensorpack:1.0",
                    "application/vnd.kamerton.tensorpack.v1"
                );
                break;
            default:
                MutateProducer(context, mutation);
                break;
        }

        void Remove(string name)
        {
            inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == name));
        }
    }

    private static void MutateFreeze(ApplyOptimizerTestContext context, string mutation)
    {
        switch (mutation)
        {
            case "freeze-alias":
                context.MutateJson("freeze_selection", value =>
                {
                    value.Remove("frozen_cohort_ordinals");
                    value["update_cohort_ordinals"] = new JsonArray();
                });
                break;
            case "freeze-missing":
                WriteFreeze("{}"u8.ToArray());
                break;
            case "freeze-type":
                WriteFreeze("{\"frozen_cohort_ordinals\":[1]}"u8.ToArray());
                break;
            case "freeze-order":
                context.WriteFreeze(["1", "0"]);
                break;
            case "freeze-canonical":
                WriteFreeze(Encoding.UTF8.GetBytes("{\"frozen_cohort_ordinals\":[]}\n"));
                break;
            case "freeze-utf8":
                WriteFreeze([0xFF]);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(mutation));
        }

        void WriteFreeze(byte[] bytes)
        {
            context.Apply.WriteArtifact("freeze_selection", bytes, ProtocolConstants.ContractId, "application/json");
        }
    }

    private static void MutateProducer(ApplyOptimizerTestContext context, string mutation)
    {
        context.MutateJson("gradient_snapshot_report", report =>
        {
            JsonNode snapshot = report["provenance"]!["snapshots"]![0]!;
            switch (mutation)
            {
                case "producer-status":
                    report["status"] = "failed";
                    report["exit_code"] = 1;
                    report["outputs"] = new JsonArray();
                    report["error"] = JsonSerializer.SerializeToNode(
                        new ProtocolError("operation_failed", "No gradient was produced.")
                    );
                    report["provenance"]!["snapshots"] = new JsonArray();
                    break;
                case "producer-parameters":
                    ChangeInput("parameters");
                    break;
                case "producer-target":
                    ChangeInput("target");
                    break;
                case "configuration":
                    snapshot["configuration_sha256"] = new string('0', 64);
                    break;
                case "generation":
                    snapshot["parameter_generation_id"] = new string('0', 64);
                    break;
                case "fingerprint":
                    snapshot["parameter_fingerprint_sha256"] = new string('0', 64);
                    break;
                case "inventory":
                    snapshot["payload_inventory_identity"]!["records"]![0]!["payload_offset_bytes"] = "999";
                    break;
                default:
                    throw new ArgumentOutOfRangeException(nameof(mutation));
            }

            void ChangeInput(string role)
            {
                report["inputs"]!.AsArray().Single(input => input!["name"]!.GetValue<string>() == role)!["sha256"] =
                    new string('0', 64);
            }
        });
    }

    private static void RequireNoUpdate(ApplyOptimizerTestContext context, string? existing = null)
    {
        context.Apply.RequireUnchangedInputs();
        context.Backward.RequireUnchangedInputs();
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(context.Apply.ReportPath));
        TrainOperationFailureTests.RequireSourceConfiguration(context.Apply, existing is not null);
        Assert.Empty(document.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.Equal(
            JsonValueKind.Null,
            document.RootElement.GetProperty("provenance").GetProperty("update_evidence").ValueKind
        );
        foreach (
            string name in new[]
            {
                "next_parameters",
                "next_optimizer_state",
                "next_optimizer_state_tensorpack",
                "next_neuron_reset_ledger",
            }
        )
        {
            if (name != existing)
            {
                Assert.False(File.Exists(context.Apply.OutputPath(name)));
            }
        }
    }
}
