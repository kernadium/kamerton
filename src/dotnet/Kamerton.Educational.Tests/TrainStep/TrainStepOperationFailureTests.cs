using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Runner;
using Kamerton.Educational.Tests.Train;
using Kamerton.SnapshotArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.TrainStep;

/// <summary>Closed request, source authority and failed publication preserve every incoming state member.</summary>
public sealed class TrainStepOperationFailureTests
{
    /// <summary>
    /// Source-context refusal retains the descriptor configuration only after complete state authentication.
    /// </summary>
    [Fact]
    public async Task ShouldRetainAuthenticatedSourceWhenSnapshotContextIsMissing()
    {
        // Given: Complete state/batch bytes with no orchestration-supplied snapshot source identities.
        using ApplyOptimizerTestContext source = new();
        using TrainStepOperationTestContext train = new(source);
        train.Context.SaveRequest();
        Dictionary<string, string?> environment = new()
        {
            [SnapshotSourceContext.CommitEnvironmentVariable] = null,
            [SnapshotSourceContext.TreeEnvironmentVariable] = null,
        };

        // When: The actual process finishes state authority admission before requesting snapshot producer facts.
        RunnerProcessParityTests.ProcessResult result = await RunnerProcessParityTests.RunBuiltAppHost(
            train.Context.DirectoryPath,
            "train-step",
            environment
        );

        // Then: A report-only execution failure preserves authenticated source provenance, not the request
        // configuration.
        Assert.Equal(1, result.ExitCode);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(train.Context.ReportPath));
        Assert.Equal(
            "training_failed_after_admission",
            report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
        );
        TrainOperationFailureTests.RequireSourceConfiguration(train.Context, authenticated: true);
        train.Context.RequireUnchangedInputs();
        Assert.Empty(report.RootElement.GetProperty("outputs").EnumerateArray());
    }

    /// <summary>
    /// Malformed requests and authenticated nonfinite input cannot publish partial graph or optimizer results.
    /// </summary>
    [Theory]
    [InlineData("missing-input", 2, Label = "missing-input")]
    [InlineData("extra-input", 2, Label = "unexpected-role")]
    [InlineData("missing-state", 2, Label = "missing-lineage")]
    [InlineData("missing-output", 2, Label = "incomplete-output-set")]
    [InlineData("roles-before-digest", 2, Label = "invalid-role-precedes-stale-input")]
    [InlineData("freeze-field", 2, Label = "invalid-freeze-field")]
    [InlineData("orphan-capture", 2, Label = "capture-without-selection")]
    [InlineData("input-container", 4, Label = "invalid-input-container")]
    [InlineData("input-nonfinite", 3, Label = "nonfinite-input")]
    [InlineData("target-shape", 2, Label = "wrong-target-shape")]
    [InlineData("publication", 4, Label = "create-once-conflict")]
    public async Task ShouldPublishNoNextStateWhenTrainStepFails(string mutation, int expectedExit)
    {
        // Given: A complete ordinary state/batch request with exactly one contradicting source or output target.
        using ApplyOptimizerTestContext source = new();
        using TrainStepOperationTestContext train = new(source);
        ForwardOperationTestContext context = train.Context;
        byte[] sentinel = [37, 91, 12];
        Mutate(context, mutation, sentinel);

        // When: The built runner performs the full ordinary admission/execution/publication path.
        RunnerProcessParityTests.ProcessResult result = await train.Run();

        // Then: Its exact failure class is reported, all source bytes survive, and no partial success is claimed.
        Assert.True(result.ExitCode == expectedExit, File.ReadAllText(context.ReportPath));
        TrainOperationFailureTests.RequireNoState(context, mutation == "publication" ? "gradient_snapshot" : null);
        if (mutation == "publication")
        {
            Assert.Equal(sentinel, File.ReadAllBytes(context.OutputPath("gradient_snapshot")));
        }
    }

    private static void Mutate(ForwardOperationTestContext context, string mutation, byte[] sentinel)
    {
        JsonArray inputs = context.Request["inputs"]!.AsArray();
        switch (mutation)
        {
            case "missing-input":
                Remove(inputs, "input");
                break;
            case "missing-state":
                Remove(inputs, "initialization_record");
                break;
            case "extra-input":
                context.WritePack("unexpected", [ForwardOperationTestContext.Floating("unexpected", [1], [1.0F])]);
                break;
            case "missing-output":
                Remove(context.Request["expected_outputs"]!.AsArray(), "gradient_snapshot");
                break;
            case "roles-before-digest":
                Remove(context.Request["expected_outputs"]!.AsArray(), "gradient_snapshot");
                inputs.Single(input => input!["name"]!.GetValue<string>() == "input")!["sha256"] = new string('0', 64);
                break;
            case "orphan-capture":
                context.DeclareOutput("diagnostic_capture");
                break;
            default:
                MutateArtifact(context, mutation, sentinel);
                break;
        }
    }

    private static void MutateArtifact(ForwardOperationTestContext context, string mutation, byte[] sentinel)
    {
        switch (mutation)
        {
            case "freeze-field":
                context.WriteArtifact(
                    "freeze_selection",
                    "{}"u8.ToArray(),
                    "kamerton:engine_protocol:1.0",
                    "application/json"
                );
                break;
            case "input-container":
                context.WriteArtifact(
                    "input",
                    [1, 2, 3],
                    "kamerton:tensorpack:1.0",
                    "application/vnd.kamerton.tensorpack.v1"
                );
                break;
            case "input-nonfinite":
                context.WritePack(
                    "input",
                    [ForwardOperationTestContext.Floating("input", [2, 2], [float.NaN, 0, 0, 0])]
                );
                break;
            case "target-shape":
                context.WritePack("target", [ForwardOperationTestContext.Floating("target", [1], [0])]);
                break;
            case "publication":
                File.WriteAllBytes(context.OutputPath("gradient_snapshot"), sentinel);
                break;
            default:
                throw new ArgumentException("Unknown failure fixture.");
        }
    }

    /// <summary>Complete state bytes do not excuse a missing or forged later-generation producer.</summary>
    [Theory]
    [InlineData(false, Label = "missing-producer")]
    [InlineData(true, Label = "contradictory-producer")]
    public async Task ShouldRejectContinuationWhenCurrentStateAuthorityIsInvalid(bool contradictProducer)
    {
        // Given: One genuine train-step and a later invocation over its complete produced state.
        using ApplyOptimizerTestContext source = new();
        using TrainStepOperationTestContext first = new(source);
        using TrainStepOperationTestContext next = new(source);
        BackwardCacheTestContext.RequireSuccess(first.Context, await first.Run());
        next.ContinueFrom(first.Context);
        if (contradictProducer)
        {
            JsonObject report = JsonNode.Parse(File.ReadAllBytes(first.Context.ReportPath))!.AsObject();
            report["provenance"]!["update_evidence"]!["after"]!["parameter_generation_id"] = new string('0', 64);
            next.Context.WriteArtifact(
                "parameter_state_report",
                JsonSerializer.SerializeToUtf8Bytes(report),
                "kamerton:engine_protocol:1.0",
                "application/json"
            );
        }
        else
        {
            Remove(next.Context.Request["inputs"]!.AsArray(), "parameter_state_report");
        }

        // When: A second numerical step attempts to admit the unauthoritative state.
        RunnerProcessParityTests.ProcessResult result = await next.Run();

        // Then: Usage refusal preserves the input generation and publishes no new state or graph evidence.
        Assert.True(result.ExitCode == 2, File.ReadAllText(next.Context.ReportPath));
        TrainOperationFailureTests.RequireNoState(next.Context);
    }

    private static void Remove(JsonArray references, string role)
    {
        references.Remove(references.Single(reference => reference!["name"]!.GetValue<string>() == role));
    }
}
