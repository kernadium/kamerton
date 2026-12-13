using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.Optimized.Tests.TrainStep;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Optimized.Tests.ApplyOptimizer;

/// <summary>
/// Real apply processes consume explicitly constructed native continuation fixtures, not claimed ordinary later-state
/// backward executions.
/// </summary>
public sealed class OptimizedApplyOptimizerContinuationTests
{
    /// <summary>
    /// The existing native continuation path independently supplies later/reset state and expected next-state bytes.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-later-generation")]
    [InlineData(true, false, Label = "bf16-later-generation")]
    [InlineData(false, true, Label = "fp32-post-reset")]
    [InlineData(true, true, Label = "bf16-post-reset")]
    public async Task ShouldMatchNativeContinuationWhenApplyingLaterGenerationGradients(bool bfloat16, bool reset)
    {
        // Given: Genuine native checkpoint/gradient bytes and an explicitly constructed authenticated boundary report.
        // This independent native fixture does not claim that the ordinary backward continuation route ran.
        using OptimizedApplyOptimizerProcessContext context = new(bfloat16);
        Assert.Equal(0, await context.Produce());
        using OptimizedExecutionCheckpoint expected = bfloat16
            ? Prepare<BFloat16>(context, reset)
            : Prepare<float>(context, reset);
        Dictionary<string, byte[]> before = context.Consumer.Process.InputBytes();

        // When: The actual dotnet_optimized apphost applies supplied gradients to the later-generation state.
        int exit = await context.Consumer.Run();

        // Then: Every next-state artifact equals native composition, with unchanged historical reset/initialization
        // inputs.
        Assert.True(exit == 0, File.ReadAllText(context.Consumer.Process.ReportPath));
        RequireOutputs(context, expected);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Consumer.Process.ReportPath));
        JsonElement evidence = report.RootElement.GetProperty("provenance").GetProperty("update_evidence");
        Assert.Equal("1", evidence.GetProperty("before").GetProperty("update_count").GetString());
        Assert.Equal("2", evidence.GetProperty("after").GetProperty("update_count").GetString());
        Assert.Equal(
            expected.ParameterGenerationId.Value,
            evidence.GetProperty("after").GetProperty("parameter_generation_id").GetString()
        );
    }

    /// <summary>
    /// A nonempty authenticated reset ledger requires its actual retained last-reset event before any update.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-missing-reset-event")]
    [InlineData(true, Label = "bf16-missing-reset-event")]
    public async Task ShouldRejectMissingResetEventWhenApplyingPostResetGradients(bool bfloat16)
    {
        // Given: The same lawful post-reset fixture with only its required last_reset_event input omitted.
        using OptimizedApplyOptimizerProcessContext context = new(bfloat16);
        Assert.Equal(0, await context.Produce());
        using OptimizedExecutionCheckpoint expected = bfloat16
            ? Prepare<BFloat16>(context, true)
            : Prepare<float>(context, true);
        context.RemoveInput("last_reset_event");
        Dictionary<string, byte[]> before = context.Consumer.Process.InputBytes();

        // When: The actual apphost attempts state admission without its required reset history.
        Assert.Equal(4, await context.Consumer.Run());

        // Then: Existing native lineage admission refuses, no output escapes, and all persisted bytes survive.
        OptimizedForwardFailureTests.RequireNoOutputs(context.Consumer.Process);
        OptimizedForwardOperationTests.RequireInputsUnchanged(before);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(context.Consumer.Process.ReportPath));
        Assert.Equal(
            "invalid_optimizer_artifact",
            report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
        );
        Assert.Equal(
            JsonValueKind.Null,
            report.RootElement.GetProperty("provenance").GetProperty("update_evidence").ValueKind
        );
    }

    private static OptimizedExecutionCheckpoint Prepare<TStorage>(
        OptimizedApplyOptimizerProcessContext context,
        bool reset
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedTrainStepProcessContext fixture = context.Producer;
        OptimizedTrainingState<TStorage> native = fixture.NativeOwner<TStorage>();
        _ = native.TrainStep(
            fixture.Configuration.WorkloadConfiguration!,
            fixture.Input<TStorage>(),
            fixture.Target<TStorage>(),
            fixture.Phase().Input.Sha256,
            fixture.Freeze(),
            fixture.Phase()
        );
        if (reset)
        {
            _ = native.ResetNeurons([new NeuronCoordinate(0, 1)], OptimizerFacadeTestContext.ActionSha256, null);
        }

        OptimizedExecution<TStorage> execution = new(fixture.Configuration, native);
        context.Consumer.WriteState(execution);
        fixture.WriteState(execution);
        using (OptimizedExecutionCheckpoint state = native.DumpCheckpoint())
        {
            if (reset)
            {
                context.Consumer.WriteArtifact(
                    "last_reset_event",
                    state.LastResetEventPayload.ToArray(),
                    ProtocolConstants.ContractId
                );
            }
        }

        OptimizedTrainingSnapshot<TStorage> before = native.Snapshot;
        OptimizedGraphForwardResult<TStorage> forward = before.Engine.Forward(
            fixture.Configuration.WorkloadConfiguration!,
            fixture.Input<TStorage>(),
            fixture.Phase().Input.Sha256
        );
        OptimizedGraphBackwardResult<TStorage> backward = before.Engine.Backward(
            fixture.Configuration.WorkloadConfiguration!,
            forward.ActivationCache,
            fixture.Target<TStorage>(),
            fixture.Phase().Input.Sha256
        );
        BindNativeFixture(context, before.Parameters, backward);
        _ = native.ApplyOptimizer(backward.Gradients, fixture.Freeze(), fixture.Phase());
        return native.DumpCheckpoint();
    }

    private static void BindNativeFixture<TStorage>(
        OptimizedApplyOptimizerProcessContext context,
        OptimizedParameterRegistry parameters,
        OptimizedGraphBackwardResult<TStorage> backward
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedTrainStepProcessContext fixture = context.Producer;
        byte[] gradients = TensorPackCodec.WriteTensorPack(
            backward.Gradients.Select(entry =>
                OptimizedTrainStepProcessContext.Record(entry.Name.CanonicalName, entry.Tensor)
            )
        );
        fixture.WriteArtifact("gradient_snapshot", gradients, OptimizedForwardRequest.TensorPackContract);
        context.Consumer.WriteArtifact("gradient_snapshot", gradients, OptimizedForwardRequest.TensorPackContract);
        fixture.WriteArtifact(
            "backward_output",
            TensorPackCodec.WriteTensorPack([
                OptimizedTrainStepProcessContext.Record("input_gradient", backward.InputGradient),
                OptimizedTrainStepProcessContext.Record("loss", backward.Loss),
            ]),
            OptimizedForwardRequest.TensorPackContract
        );
        EngineRequest request = fixture.ParsedRequest;
        JsonObject snapshot = BindSnapshot(context, parameters, request, gradients);
        ArtifactReference[] inputs =
        [
            .. request.Inputs.Where(input => input.Name is "parameters" or "input" or "target"),
        ];
        ArtifactReference[] outputs =
        [
            .. request.Inputs.Where(input => input.Name is "gradient_snapshot" or "backward_output"),
        ];
        // Deliberate schema-valid boundary fixture over real native bytes; retained process producer metadata is a
        // fixture template,
        // not evidence that the ordinary backward continuation route ran.
        EngineRequest boundary = new(
            request.ContractId,
            "native-continuation-boundary-fixture",
            "backward",
            request.OutputDirectory,
            request.RequestedExecution,
            false,
            request.Configuration,
            inputs,
            [
                .. outputs.Select(output => new OutputDeclaration(
                    output.Name,
                    output.ContractId,
                    output.MediaType,
                    output.Path
                )),
            ]
        );
        EngineReport report = new(
            boundary.ContractId,
            boundary.RequestId,
            ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(boundary)),
            "backward",
            ProtocolConstants.SuccessStatus,
            0,
            request.RequestedExecution,
            request.RequestedExecution,
            inputs,
            outputs,
            null,
            null,
            null,
            OptimizedTrainingReport.Provenance(snapshots: [JsonSerializer.SerializeToElement(snapshot)])
        );
        context.Consumer.WriteArtifact(
            "gradient_snapshot_report",
            ProtocolJson.SerializeReport(report),
            ProtocolConstants.ContractId
        );
    }

    /// <summary>
    /// The producer's snapshot rebound to these native parameters and this gradient payload's inventory.
    /// </summary>
    private static JsonObject BindSnapshot(
        OptimizedApplyOptimizerProcessContext context,
        OptimizedParameterRegistry parameters,
        EngineRequest request,
        byte[] gradients
    )
    {
        ArtifactReference payload = request.Inputs.Single(input => input.Name == "gradient_snapshot");
        using MemoryStream source = new(gradients, writable: false);
        JsonElement inventory = SnapshotTensorArtifacts.ReadInventory(
            source,
            (ulong)gradients.Length,
            payload.Sha256,
            new TensorPackResourceBudget((ulong)gradients.Length, uint.MaxValue, (ulong)gradients.Length)
        );
        JsonObject snapshot = context.Report["provenance"]!["snapshots"]![0]!.DeepClone().AsObject();
        snapshot["parameter_generation_id"] = parameters.ParameterGenerationId.Value;
        snapshot["parameter_fingerprint_sha256"] = parameters.Fingerprint.Value;
        snapshot["snapshot_identity"]!["producer_verb"] = "backward";
        snapshot["payload_inventory_identity"] = JsonSerializer.SerializeToNode(
            new
            {
                artifact = OptimizedPhaseIdentity.Content(payload),
                records = inventory,
                records_sha256 = ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(inventory)),
            }
        );
        return snapshot;
    }

    private static void RequireOutputs(
        OptimizedApplyOptimizerProcessContext context,
        OptimizedExecutionCheckpoint expected
    )
    {
        OptimizedOperationTestAssertions.RequireCheckpointOutputs(context.Consumer.Process.OutputPath, expected);
    }
}
