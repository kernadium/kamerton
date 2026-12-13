using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Tests.ApplyOptimizer;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.Reset;
using Kamerton.Optimized.Tests.Train;
using Kamerton.Optimized.Tests.TrainStep;
using Xunit;

namespace Kamerton.Optimized.Tests.TrainingState;

/// <summary>
/// Actual cross-operation later/reset report chains, including BF16 refusal and split-phase byte parity.
/// </summary>
public sealed class OptimizedContinuationRiskTests
{
    /// <summary>
    /// A genuine backward report over later/reset parameters feeds apply without a fabricated producer boundary.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-later")]
    [InlineData(true, false, Label = "bf16-later")]
    [InlineData(false, true, Label = "fp32-reset")]
    [InlineData(true, true, Label = "bf16-reset")]
    public async Task ShouldMatchTrainStepWhenActualStateBackwardAndApplyProcessesCompose(
        bool bfloat16,
        bool resetProducer
    )
    {
        // Given: Actual ordinary state producer bytes carried into backward, apply and a monolithic control.
        using OptimizedTrainStepProcessContext updated = new(bfloat16);
        using OptimizedResetProcessContext reset = new(bfloat16);
        Assert.Equal(0, resetProducer ? await reset.State.Run() : await updated.Run());
        OptimizedForwardProcessContext producer = resetProducer ? reset.Process : updated.Process;
        using OptimizedApplyOptimizerProcessContext split = new(bfloat16);
        using OptimizedTrainStepProcessContext control = new(bfloat16);
        split.Producer.ContinueFrom(producer);
        split.Consumer.ContinueFrom(producer);
        split.RemoveInput("parameter_state_report");
        control.ContinueFrom(producer);
        Dictionary<string, byte[]> sources = split.Consumer.Process.InputBytes();

        // When: Real backward adopts the report's generation; its own real report then authorizes isolated apply.
        Assert.Equal(0, await split.Produce(backward: true));
        Assert.Equal(0, await split.Consumer.Run());
        Assert.Equal(0, await control.Run());

        // Then: All four next-state artifacts match and the source state is unchanged.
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
                File.ReadAllBytes(control.Process.OutputPath(role)),
                File.ReadAllBytes(split.Consumer.Process.OutputPath(role))
            );
        }
        Assert.Equal("backward", split.Report["verb"]!.GetValue<string>());
        OptimizedForwardOperationTests.RequireInputsUnchanged(sources);
    }

    /// <summary>The shared report join rejects BF16 contradictions through both additional state consumers.</summary>
    [Theory]
    [InlineData(false, Label = "bf16-train-contradiction")]
    [InlineData(true, Label = "bf16-reset-contradiction")]
    public async Task ShouldPreserveStateWhenBfloat16ConsumerReportGenerationContradicts(bool resetConsumer)
    {
        // Given: Actual updated BF16 parameters and an authenticated report with a wrong after-generation.
        using OptimizedTrainStepProcessContext producer = new(bfloat16: true);
        using OptimizedTrainProcessContext train = new(bfloat16: true);
        using OptimizedResetProcessContext reset = new(bfloat16: true);
        Assert.Equal(0, await producer.Run());
        OptimizedTrainStepProcessContext consumer = resetConsumer ? reset.State : train.Step;
        consumer.ContinueFrom(producer.Process);
        JsonObject report = JsonNode.Parse(File.ReadAllBytes(producer.Process.ReportPath))!.AsObject();
        report["provenance"]!["update_evidence"]!["after"]!["parameter_generation_id"] = new string('0', 64);
        consumer.WriteArtifact(
            "parameter_state_report",
            ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(report)),
            ProtocolConstants.ContractId
        );
        Dictionary<string, byte[]> inputs = consumer.Process.InputBytes();

        // When: The actual train or reset process joins all state members before execution.
        Assert.Equal(2, resetConsumer ? await reset.State.Run() : await train.Run());

        // Then: Neither consumer publishes output or trusted source provenance from the contradictory authority.
        OptimizedForwardFailureTests.RequireNoOutputs(consumer.Process);
        OptimizedForwardOperationTests.RequireInputsUnchanged(inputs);
        OptimizedTrainFailureTests.RequireSourceConfiguration(consumer.Process, authenticated: false);
    }
}
