using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Backward;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.Reset;
using Kamerton.Optimized.Tests.Train;
using Kamerton.Optimized.Tests.TrainStep;
using Kamerton.TensorPack;
using Xunit;

namespace Kamerton.Optimized.Tests.TrainingState;

/// <summary>
/// Real current-format producer/consumer processes preserve semantic generations and exact native composition.
/// </summary>
public sealed class OptimizedStateContinuationTests
{
    /// <summary>
    /// All-frozen later state still advances freshness; train and train-step compose to the same four next artifacts.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-adam")]
    [InlineData(true, false, Label = "bf16-adam")]
    [InlineData(false, true, Label = "fp32-q8")]
    [InlineData(true, true, Label = "bf16-q8")]
    public async Task ShouldMatchNativeStateWhenFrozenLaterReportsFeedBothTrainingVerbs(bool bfloat16, bool hybrid)
    {
        // Given: An actual frozen producer and two relocated consumers with identical original batch/freeze contents.
        using OptimizedTrainStepProcessContext first = new(bfloat16, hybrid);
        using OptimizedTrainStepProcessContext step = new(bfloat16, hybrid);
        using OptimizedTrainProcessContext train = new(bfloat16, hybrid);
        first.FreezeAll(true);
        step.FreezeAll(true);
        train.Step.FreezeAll(true);
        Assert.Equal(0, await first.Run());
        step.ContinueFrom(first.Process);
        train.Step.ContinueFrom(first.Process);
        Dictionary<string, byte[]> inputs = step.Process.InputBytes();

        // When: Both ordinary training verbs consume the exact producer-bound later state.
        Assert.Equal(0, await step.Run());
        Assert.Equal(0, await train.Run());

        // Then: Four next artifacts match native composition, while unchanged parameters cannot erase generation
        // advances.
        if (bfloat16)
        {
            RequireNext<BFloat16>(step);
        }
        else
        {
            RequireNext<float>(step);
        }
        foreach (
            string role in new[]
            {
                "next_parameters",
                "next_optimizer_state",
                "next_optimizer_state_tensorpack",
                "next_neuron_reset_ledger",
            }
        )
        {
            Assert.Equal(
                File.ReadAllBytes(step.Process.OutputPath(role)),
                File.ReadAllBytes(train.Process.OutputPath(role))
            );
        }

        JsonElement prior = OptimizedStateAuthorityTestContext
            .Provenance(first.Process)
            .GetProperty("update_evidence")
            .GetProperty("after");
        JsonElement current = OptimizedStateAuthorityTestContext
            .Provenance(step.Process)
            .GetProperty("update_evidence");
        Assert.Equal(
            prior.GetProperty("parameter_generation_id").GetString(),
            current.GetProperty("before").GetProperty("parameter_generation_id").GetString()
        );
        Assert.NotEqual(
            prior.GetProperty("parameter_generation_id").GetString(),
            current.GetProperty("after").GetProperty("parameter_generation_id").GetString()
        );
        Assert.Equal("2", current.GetProperty("after").GetProperty("update_count").GetString());
        Assert.Equal(
            File.ReadAllBytes(Path.Combine(first.Process.DirectoryPath, "parameters")),
            File.ReadAllBytes(step.Process.OutputPath("next_parameters"))
        );
        OptimizedForwardOperationTests.RequireInputsUnchanged(inputs);
    }

    /// <summary>
    /// Both graph consumers adopt actual later/reset generations independently of their primary-byte fingerprints.
    /// </summary>
    [Theory]
    [InlineData(false, "forward", true, Label = "fp32-reset-forward")]
    [InlineData(true, "forward", true, Label = "bf16-reset-forward")]
    [InlineData(false, "backward", true, Label = "fp32-reset-backward")]
    [InlineData(true, "backward", true, Label = "bf16-reset-backward")]
    [InlineData(false, "forward", false, Label = "fp32-later-forward")]
    [InlineData(true, "forward", false, Label = "bf16-later-forward")]
    [InlineData(false, "backward", false, Label = "fp32-later-backward")]
    [InlineData(true, "backward", false, Label = "bf16-later-backward")]
    public async Task ShouldMatchNativeGraphWhenStateProducerSuppliesItsExactAuthority(
        bool bfloat16,
        string verb,
        bool resetProducer
    )
    {
        // Given: One actual reset producer with its report, event and exact post-reset state copied to a graph
        // consumer.
        using OptimizedResetProcessContext reset = new(bfloat16);
        using OptimizedTrainStepProcessContext updated = new(bfloat16);
        using OptimizedTrainStepProcessContext graph = new(bfloat16);
        updated.FreezeAll(true);
        Assert.Equal(0, resetProducer ? await reset.State.Run() : await updated.Run());
        graph.ContinueFrom(resetProducer ? reset.Process : updated.Process);
        byte[][] expected = bfloat16
            ? GraphBytes<BFloat16>(graph, verb, out string fingerprint)
            : GraphBytes<float>(graph, verb, out fingerprint);
        string generation;
        using (
            JsonDocument descriptor = JsonDocument.Parse(
                File.ReadAllBytes(Path.Combine(graph.Process.DirectoryPath, "optimizer_state"))
            )
        )
        {
            generation = descriptor.RootElement.GetProperty("parameter_generation_id").GetString()!;
        }
        OptimizedStateAuthorityTestContext.ConfigureGraph(graph, verb);
        Dictionary<string, byte[]> inputs = graph.Process.InputBytes();

        // When: The ordinary graph route adopts the explicit producer generation.
        Assert.Equal(0, await graph.Run());

        // Then: Outputs agree with the native graph; backward keeps semantic generation and independent fingerprint.
        string[] roles = verb == "forward" ? ["output", "loss"] : ["backward_output", "gradient_snapshot"];
        for (int index = 0; index < roles.Length; index++)
        {
            Assert.Equal(expected[index], File.ReadAllBytes(graph.Process.OutputPath(roles[index])));
        }

        if (verb == "backward")
        {
            JsonElement snapshot = OptimizedBackwardProcessContext.ReadSnapshot(graph.Process);
            Assert.Equal(generation, snapshot.GetProperty("parameter_generation_id").GetString());
            Assert.Equal(fingerprint, snapshot.GetProperty("parameter_fingerprint_sha256").GetString());
            Assert.NotEqual(
                snapshot.GetProperty("parameter_generation_id").GetString(),
                snapshot.GetProperty("parameter_fingerprint_sha256").GetString()
            );
        }
        OptimizedForwardOperationTests.RequireInputsUnchanged(inputs);
    }

    /// <summary>
    /// Training after a direct reset retains its historical event without replaying parameter initialization.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-reset-train")]
    [InlineData(true, Label = "bf16-reset-train")]
    public async Task ShouldMatchNativeUpdateWhenTrainingConsumesActualResetState(bool bfloat16)
    {
        // Given: A complete reset producer whose next state and retained event feed a new ordinary training step.
        using OptimizedResetProcessContext reset = new(bfloat16);
        using OptimizedTrainStepProcessContext step = new(bfloat16);
        Assert.Equal(0, await reset.State.Run());
        step.ContinueFrom(reset.Process);
        Dictionary<string, byte[]> inputs = step.Process.InputBytes();

        // When: One ordinary train-step consumes the report-bound reset generation.
        Assert.Equal(0, await step.Run());

        // Then: Every next state byte matches native composition, and historical event bytes are untouched.
        if (bfloat16)
        {
            RequireNext<BFloat16>(step);
        }
        else
        {
            RequireNext<float>(step);
        }
        Assert.Equal(
            File.ReadAllBytes(reset.Process.OutputPath("neuron_reset_event")),
            File.ReadAllBytes(Path.Combine(step.Process.DirectoryPath, "last_reset_event"))
        );
        OptimizedForwardOperationTests.RequireInputsUnchanged(inputs);
    }

    private static void RequireNext<TStorage>(OptimizedTrainStepProcessContext context)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedTrainingState<TStorage> native = OptimizedStateAuthorityTestContext.Resume<TStorage>(context);
        _ = native.TrainStep(
            context.Configuration.WorkloadConfiguration!,
            context.Input<TStorage>(),
            context.Target<TStorage>(),
            "native-next",
            context.Freeze(),
            context.Phase()
        );
        using OptimizedExecutionCheckpoint checkpoint = native.DumpCheckpoint();
        OptimizedStateAuthorityTestContext.RequireCheckpoint(context.Process, checkpoint);
    }

    private static byte[][] GraphBytes<TStorage>(
        OptimizedTrainStepProcessContext context,
        string verb,
        out string fingerprint
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedTrainingState<TStorage> native = OptimizedStateAuthorityTestContext.Resume<TStorage>(context);
        fingerprint = native.Snapshot.Parameters.Fingerprint.Value;
        OptimizedGraphForwardResult<TStorage> forward = native.Snapshot.Engine.Forward(
            context.Configuration.WorkloadConfiguration!,
            context.Input<TStorage>(),
            "native-graph"
        );
        OptimizedGraphBackwardResult<TStorage> backward = native.Snapshot.Engine.Backward(
            context.Configuration.WorkloadConfiguration!,
            forward.ActivationCache,
            context.Target<TStorage>(),
            "native-graph"
        );
        return verb == "forward"
            ?
            [
                TensorPackCodec.WriteTensorPack([OptimizedTrainStepProcessContext.Record("output", forward.Output)]),
                TensorPackCodec.WriteTensorPack([OptimizedTrainStepProcessContext.Record("loss", backward.Loss)]),
            ]
            :
            [
                TensorPackCodec.WriteTensorPack([
                    OptimizedTrainStepProcessContext.Record("input_gradient", backward.InputGradient),
                    OptimizedTrainStepProcessContext.Record("loss", backward.Loss),
                ]),
                TensorPackCodec.WriteTensorPack(
                    backward.Gradients.Select(entry =>
                        OptimizedTrainStepProcessContext.Record(entry.Name.CanonicalName, entry.Tensor)
                    )
                ),
            ];
    }
}
