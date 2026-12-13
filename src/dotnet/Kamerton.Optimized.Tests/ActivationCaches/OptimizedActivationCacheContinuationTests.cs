using System.IO;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Runner.Forward;
using Kamerton.Optimized.Tests.ApplyOptimizer;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.Optimized.Tests.Reset;
using Kamerton.Optimized.Tests.TrainingState;
using Kamerton.Optimized.Tests.TrainStep;
using Xunit;

namespace Kamerton.Optimized.Tests.ActivationCaches;

/// <summary>
/// Actual later-generation and reset cache producers compose with native SIMD backward and optimizer state.
/// </summary>
public sealed class OptimizedActivationCacheContinuationTests
{
    /// <summary>
    /// Cache authority, not a parameter-byte fingerprint, carries the state generation through a complete update.
    /// </summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-frozen-generation")]
    [InlineData(true, false, Label = "bf16-frozen-generation")]
    [InlineData(false, true, Label = "fp32-post-reset")]
    [InlineData(true, true, Label = "bf16-post-reset")]
    public async Task ShouldMatchOrdinaryUpdateWhenCacheCarriesActualStateGeneration(bool bfloat16, bool resetProducer)
    {
        // Given: An actual state producer and independent forward, ordinary backward, and cache-consuming owners.
        using OptimizedTrainStepProcessContext source = new(bfloat16);
        using OptimizedResetProcessContext reset = new(bfloat16);
        using OptimizedTrainStepProcessContext forward = new(bfloat16);
        using OptimizedApplyOptimizerProcessContext ordinary = new(bfloat16);
        using OptimizedApplyOptimizerProcessContext cached = new(bfloat16);
        source.FreezeAll(true);
        Assert.Equal(0, resetProducer ? await reset.State.Run() : await source.Run());
        OptimizedForwardProcessContext producer = resetProducer ? reset.Process : source.Process;
        foreach (OptimizedTrainStepProcessContext graph in new[] { forward, ordinary.Producer, cached.Producer })
        {
            graph.ContinueFrom(producer);
        }
        ordinary.Consumer.ContinueFrom(producer, includeReport: false);
        cached.Consumer.ContinueFrom(producer, includeReport: false);
        OptimizedStateAuthorityTestContext.ConfigureGraph(forward, "forward");
        forward.Process.DeclareOutput("activation_cache");
        await OptimizedActivationCacheOperationTests.Run(forward.Process);

        // When: Backward restores a fresh native cache using its original forward report, then its gradient feeds
        // ordinary apply.
        Assert.Equal(0, await ordinary.Produce(backward: true));
        OptimizedStateAuthorityTestContext.ConfigureGraph(cached.Producer, "backward");
        OptimizedActivationCacheOperationTests.ConfigureCached(
            cached.Producer.Process,
            forward.Process,
            forward.Process
        );
        await OptimizedActivationCacheOperationTests.Run(cached.Producer.Process);
        cached.Consumer.WriteArtifact(
            "gradient_snapshot",
            File.ReadAllBytes(cached.Producer.Process.OutputPath("gradient_snapshot")),
            OptimizedForwardRequest.TensorPackContract
        );
        cached.Consumer.WriteArtifact(
            "gradient_snapshot_report",
            File.ReadAllBytes(cached.Producer.Process.ReportPath),
            ProtocolConstants.ContractId
        );
        Assert.Equal(0, await ordinary.Consumer.Run());
        Assert.Equal(0, await cached.Consumer.Run());

        // Then: Both numerical artifacts and all four next-state artifacts match, with an independent semantic
        // generation.
        using JsonDocument descriptor = JsonDocument.Parse(
            File.ReadAllBytes(producer.OutputPath("next_optimizer_state"))
        );
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(forward.Process.ReportPath));
        string generation = descriptor.RootElement.GetProperty("parameter_generation_id").GetString()!;
        JsonElement snapshot = report.RootElement.GetProperty("provenance").GetProperty("snapshots")[0];
        Assert.Equal(generation, snapshot.GetProperty("parameter_generation_id").GetString());
        Assert.NotEqual(generation, snapshot.GetProperty("parameter_fingerprint_sha256").GetString());
        foreach (string role in new[] { "backward_output", "gradient_snapshot" })
        {
            Assert.Equal(
                File.ReadAllBytes(ordinary.Producer.Process.OutputPath(role)),
                File.ReadAllBytes(cached.Producer.Process.OutputPath(role))
            );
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
                File.ReadAllBytes(ordinary.Consumer.Process.OutputPath(role)),
                File.ReadAllBytes(cached.Consumer.Process.OutputPath(role))
            );
        }
    }
}
