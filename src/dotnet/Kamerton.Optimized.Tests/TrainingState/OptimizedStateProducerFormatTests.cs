using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Tests.ApplyOptimizer;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.Train;
using Kamerton.TestSupport.Runner;
using Xunit;

namespace Kamerton.Optimized.Tests.TrainingState;

/// <summary>
/// Malformed persisted producer strings are format errors, not execution failures or identity mismatches.
/// </summary>
public sealed class OptimizedStateProducerFormatTests : StateProducerFormatSuite
{
    internal override async Task<int> RunMutatedGradientReportAsync(Action<JsonObject> mutate)
    {
        using OptimizedApplyOptimizerProcessContext context = new();
        Assert.Equal(0, await context.Produce());
        mutate(context.Report);
        context.WriteReport();
        Dictionary<string, byte[]> inputs = context.Consumer.Process.InputBytes();
        int exitCode = await context.Consumer.Run();
        OptimizedForwardOperationTests.RequireInputsUnchanged(inputs);
        OptimizedForwardFailureTests.RequireNoOutputs(context.Consumer.Process);
        OptimizedTrainFailureTests.RequireSourceConfiguration(context.Consumer.Process, authenticated: false);
        return exitCode;
    }

    internal override async Task<int> RunMutatedSingleStepStateReportAsync(Action<JsonObject> mutate)
    {
        using OptimizedTrainProcessContext producer = new();
        using OptimizedTrainProcessContext consumer = new();
        return await RunConsumerFromProducerAsync(producer, consumer, mutate);
    }

    internal override async Task<int> RunMutatedTwoStepStateReportAsync(Action<JsonObject> mutate)
    {
        using OptimizedTrainProcessContext producer = new(bfloat16: true, count: 2);
        using OptimizedTrainProcessContext consumer = new(bfloat16: true);
        return await RunConsumerFromProducerAsync(producer, consumer, mutate);
    }

    private static async Task<int> RunConsumerFromProducerAsync(
        OptimizedTrainProcessContext producer,
        OptimizedTrainProcessContext consumer,
        Action<JsonObject> mutate
    )
    {
        Assert.Equal(0, await producer.Run());
        consumer.Step.ContinueFrom(producer.Process);
        JsonObject report = JsonNode.Parse(File.ReadAllBytes(producer.Process.ReportPath))!.AsObject();
        mutate(report);
        consumer.Step.WriteArtifact(
            "parameter_state_report",
            ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(report)),
            ProtocolConstants.ContractId
        );
        Dictionary<string, byte[]> inputs = consumer.Process.InputBytes();
        int exitCode = await consumer.Run();
        OptimizedForwardOperationTests.RequireInputsUnchanged(inputs);
        OptimizedForwardFailureTests.RequireNoOutputs(consumer.Process);
        OptimizedTrainFailureTests.RequireSourceConfiguration(consumer.Process, authenticated: false);
        return exitCode;
    }
}
