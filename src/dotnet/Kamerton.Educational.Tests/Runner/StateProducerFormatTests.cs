using System;
using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Train;
using Kamerton.TestSupport.Runner;

namespace Kamerton.Educational.Tests.Runner;

/// <summary>
/// Malformed persisted producer strings are format errors, not execution failures or identity mismatches.
/// </summary>
public sealed class StateProducerFormatTests : StateProducerFormatSuite
{
    internal override async Task<int> RunMutatedGradientReportAsync(Action<JsonObject> mutate)
    {
        using ApplyOptimizerTestContext context = new();
        await context.Prepare();
        context.MutateJson("gradient_snapshot_report", mutate);
        RunnerProcessParityTests.ProcessResult result = await context.Run();
        TrainOperationFailureTests.RequireNoState(context.Apply);
        return result.ExitCode;
    }

    internal override async Task<int> RunMutatedSingleStepStateReportAsync(Action<JsonObject> mutate)
    {
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext producer = new(source);
        return await RunConsumerFromProducerAsync(source, producer, mutate);
    }

    internal override async Task<int> RunMutatedTwoStepStateReportAsync(Action<JsonObject> mutate)
    {
        using ApplyOptimizerTestContext source = new();
        using TrainOperationTestContext producer = new(source, 2);
        return await RunConsumerFromProducerAsync(source, producer, mutate);
    }

    private static async Task<int> RunConsumerFromProducerAsync(
        ApplyOptimizerTestContext source,
        TrainOperationTestContext producer,
        Action<JsonObject> mutate
    )
    {
        using TrainOperationTestContext consumer = new(source);
        BackwardCacheTestContext.RequireSuccess(producer.Context, await producer.Run());
        consumer.ContinueFrom(producer.Context);
        JsonObject report = JsonNode.Parse(File.ReadAllBytes(producer.Context.ReportPath))!.AsObject();
        mutate(report);
        consumer.Context.WriteArtifact(
            "parameter_state_report",
            ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(report)),
            ProtocolConstants.ContractId,
            "application/json"
        );
        RunnerProcessParityTests.ProcessResult result = await consumer.Run();
        TrainOperationFailureTests.RequireNoState(consumer.Context);
        return result.ExitCode;
    }
}
