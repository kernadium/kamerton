using System.IO;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Tests.ApplyOptimizer;
using Kamerton.Educational.Tests.Backward;
using Kamerton.Educational.Tests.Forward;
using Kamerton.Educational.Tests.Reset;
using Xunit;

namespace Kamerton.Educational.Tests.ActivationCaches;

/// <summary>
/// Saved caches preserve actual later-state authority through backward and a subsequent optimizer update.
/// </summary>
public sealed class ActivationCacheContinuationTests
{
    /// <summary>Both direct reset and byte-frozen later generations compose exactly like ordinary backward.</summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-frozen-generation")]
    [InlineData(true, false, Label = "bf16-frozen-generation")]
    [InlineData(false, true, Label = "fp32-post-reset")]
    [InlineData(true, true, Label = "bf16-post-reset")]
    public async Task ShouldMatchOrdinaryUpdateWhenCacheCarriesActualStateGeneration(bool bfloat16, bool resetProducer)
    {
        // Given: A real state producer, with three independent graph consumers of its exact parameter bytes and
        // authority.
        using ApplyOptimizerTestContext source = new(bfloat16);
        using ApplyOptimizerTestContext forward = new(bfloat16);
        using ApplyOptimizerTestContext ordinary = new(bfloat16);
        using ApplyOptimizerTestContext cached = new(bfloat16);
        using ResetOperationTestContext reset = new(source);
        if (resetProducer)
        {
            BackwardCacheTestContext.RequireSuccess(reset.Context, await reset.Run());
        }
        else
        {
            ApplyOptimizerContinuationTests.FreezeAll(source);
            await source.Prepare();
            BackwardCacheTestContext.RequireSuccess(source.Apply, await source.Run());
        }

        foreach (ApplyOptimizerTestContext consumer in new[] { forward, ordinary, cached })
        {
            if (resetProducer)
            {
                consumer.ContinueFromReset(reset.Context);
            }
            else
            {
                consumer.ContinueFrom(source);
            }
        }

        await RunForwardWithCache(forward.Backward);

        // When: A fresh process restores only the cache producer's authority, then applies its actual gradient report.
        await ordinary.Prepare();
        ActivationCacheOperationTests.ConfigureCached(cached.Backward, forward.Backward, forward.Backward);
        await ActivationCacheOperationTests.Run(cached.Backward);
        SupplyCachedGradients(cached);
        BackwardCacheTestContext.RequireSuccess(ordinary.Apply, await ordinary.Run());
        BackwardCacheTestContext.RequireSuccess(cached.Apply, await cached.Run());

        // Then: Semantic generation is retained independently of parameter fingerprint, and both complete updates agree
        // byte-for-byte.
        ForwardOperationTestContext producer = resetProducer ? reset.Context : source.Apply;
        using JsonDocument descriptor = JsonDocument.Parse(
            File.ReadAllBytes(producer.OutputPath("next_optimizer_state"))
        );
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(forward.Backward.ReportPath));
        string generation = descriptor.RootElement.GetProperty("parameter_generation_id").GetString()!;
        Assert.Equal(
            generation,
            report
                .RootElement.GetProperty("provenance")
                .GetProperty("snapshots")[0]
                .GetProperty("parameter_generation_id")
                .GetString()
        );
        Assert.NotEqual(
            generation,
            report
                .RootElement.GetProperty("provenance")
                .GetProperty("snapshots")[0]
                .GetProperty("parameter_fingerprint_sha256")
                .GetString()
        );
        foreach (string role in new[] { "backward_output", "gradient_snapshot" })
        {
            Assert.Equal(
                File.ReadAllBytes(ordinary.Backward.OutputPath(role)),
                File.ReadAllBytes(cached.Backward.OutputPath(role))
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
                File.ReadAllBytes(ordinary.Apply.OutputPath(role)),
                File.ReadAllBytes(cached.Apply.OutputPath(role))
            );
        }
    }

    /// <summary>Runs a forward that publishes its output, loss and activation cache.</summary>
    private static async Task RunForwardWithCache(ForwardOperationTestContext context)
    {
        context.Request["verb"] = "forward";
        context.Request["expected_outputs"] = new JsonArray();
        context.DeclareOutput("output");
        context.DeclareOutput("loss");
        context.DeclareOutput("activation_cache");
        await ActivationCacheOperationTests.Run(context);
    }

    /// <summary>Hands the cached backward's gradient snapshot and its report to the cached apply request.</summary>
    private static void SupplyCachedGradients(ApplyOptimizerTestContext cached)
    {
        cached.Apply.WriteArtifact(
            "gradient_snapshot",
            File.ReadAllBytes(cached.Backward.OutputPath("gradient_snapshot")),
            ForwardRequestContract.TensorPackContract,
            ForwardRequestContract.TensorPackMediaType
        );
        cached.Apply.WriteArtifact(
            "gradient_snapshot_report",
            File.ReadAllBytes(cached.Backward.ReportPath),
            ProtocolConstants.ContractId,
            "application/json"
        );
    }
}
