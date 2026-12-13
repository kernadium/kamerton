using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.TrainStep;
using Kamerton.TestSupport.ActivationCache;
using Xunit;

namespace Kamerton.Optimized.Tests.ActivationCaches;

/// <summary>The optimized engine's real process fixture behind the shared activation-cache tests.</summary>
internal sealed class OptimizedActivationCacheEngine : ActivationCacheEngine
{
    internal static OptimizedActivationCacheEngine Instance { get; } = new();

    internal override string EngineId => "dotnet_optimized";

    internal override string TensorPackContract => OptimizedForwardRequest.TensorPackContract;

    internal override string TensorPackMediaType => OptimizedForwardRequest.TensorPackMediaType;

    internal override IActivationCacheProcessContext Create(bool bfloat16 = false, bool crossEntropy = false)
    {
        return new OptimizedForwardProcessContext(
            bfloat16,
            crossEntropy ? "softmax_cross_entropy" : "mean_squared_error"
        );
    }

    internal override IActivationCacheProcessContext CreateWithOtherParameters()
    {
        OptimizedForwardProcessContext other = new();
        other.WritePack(
            "parameters",
            [
                .. OptimizedExecutionTestContext
                    .Parameters(other.Model)
                    .OrderBy(pair => pair.Key, StringComparer.Ordinal)
                    .Select(pair =>
                        OptimizedForwardProcessContext.Floating(
                            pair.Key,
                            pair.Value.Shape.Dimensions.ToArray(),
                            [.. pair.Value.Values.ToArray().Select(value => value + 0.125F)]
                        )
                    ),
            ]
        );
        return other;
    }

    internal override async Task RunProducer(IActivationCacheProcessContext producer)
    {
        OptimizedForwardProcessContext context = (OptimizedForwardProcessContext)producer;
        Dictionary<string, byte[]> inputs = context.InputBytes();
        int exit = await context.Run(environment: OptimizedTrainStepProcessContext.SourceEnvironment);
        Assert.True(exit == 0, File.ReadAllText(context.ReportPath));
        OptimizedForwardOperationTests.RequireInputsUnchanged(inputs);
    }

    internal override async Task RunDump(IActivationCacheProcessContext dump)
    {
        // The byte-only dump must also run with hardware intrinsics disabled.
        Assert.Equal(
            0,
            await ((OptimizedForwardProcessContext)dump).Run(
                disableHardwareIntrinsics: true,
                environment: OptimizedTrainStepProcessContext.SourceEnvironment
            )
        );
    }

    internal override Task<int> RunConsumer(IActivationCacheProcessContext consumer)
    {
        return ((OptimizedForwardProcessContext)consumer).Run(
            environment: OptimizedTrainStepProcessContext.SourceEnvironment
        );
    }

    internal override void ConfigureBackward(IActivationCacheProcessContext context)
    {
        context.Request["verb"] = "backward";
        context.Request["expected_outputs"] = new JsonArray();
        context.DeclareOutput("gradient_snapshot");
        context.DeclareOutput("backward_output");
    }

    internal override void WriteTarget(IActivationCacheProcessContext context, float[] values)
    {
        ((OptimizedForwardProcessContext)context).WritePack(
            "target",
            [OptimizedForwardProcessContext.Floating("target", [2, 2], values)]
        );
    }

    internal override IBatchDispatchFixture OpenBatchDispatch()
    {
        return new OptimizedBatchFixture();
    }
}
