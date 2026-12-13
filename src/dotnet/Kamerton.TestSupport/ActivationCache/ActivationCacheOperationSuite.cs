using System.IO;
using System.Text.Json;
using System.Threading.Tasks;
using Xunit;

namespace Kamerton.TestSupport.ActivationCache;

/// <summary>Real-process cache lifecycle and immutable republication, written once for each engine.</summary>
public abstract class ActivationCacheOperationSuite
{
    /// <summary>The engine whose cache lifecycle these tests run; each test project supplies one adapter.</summary>
    internal abstract ActivationCacheEngine Engine { get; }

    /// <summary>Saved cache and republished cache both compose to the exact ordinary backward result.</summary>
    [Theory]
    [InlineData(false, false, Label = "fp32-mse")]
    [InlineData(true, false, Label = "bf16-mse")]
    [InlineData(false, true, Label = "fp32-cross-entropy")]
    [InlineData(true, true, Label = "bf16-cross-entropy")]
    public async Task ShouldMatchOrdinaryBackwardWhenOriginalCacheIsRepublished(bool bfloat16, bool crossEntropy)
    {
        // Given: One real forward producer and independent requests over identical nonzero source parameters.
        using IActivationCacheProcessContext producer = Engine.Create(bfloat16, crossEntropy);
        using IActivationCacheProcessContext dump = Engine.Create(bfloat16, crossEntropy);
        using IActivationCacheProcessContext ordinary = Engine.Create(bfloat16, crossEntropy);
        using IActivationCacheProcessContext cached = Engine.Create(bfloat16, crossEntropy);
        using IActivationCacheProcessContext replay = Engine.Create(bfloat16, crossEntropy);
        producer.DeclareOutput("activation_cache");
        await Engine.RunProducer(producer);
        Engine.ConfigureDump(dump, producer);

        // When: Dump republishes bytes without a batch, then independent consumers restore fresh native cache
        // authority.
        await Engine.RunDump(dump);
        Engine.ConfigureBackward(ordinary);
        Engine.ConfigureCached(cached, producer, producer);
        Engine.ConfigureCached(replay, dump, producer);
        await Engine.RunProducer(ordinary);
        await Engine.RunProducer(cached);
        await Engine.RunProducer(replay);

        // Then: Original producer identity and byte-for-byte cache survive; both backward artifacts match ordinary
        // execution.
        Assert.Equal(
            File.ReadAllBytes(producer.OutputPath("activation_cache")),
            File.ReadAllBytes(dump.OutputPath("activation_cache"))
        );
        using JsonDocument originalReport = JsonDocument.Parse(File.ReadAllBytes(producer.ReportPath));
        using JsonDocument dumpReport = JsonDocument.Parse(File.ReadAllBytes(dump.ReportPath));
        Assert.Equal(
            originalReport.RootElement.GetProperty("provenance").GetProperty("snapshots").GetRawText(),
            dumpReport.RootElement.GetProperty("provenance").GetProperty("snapshots").GetRawText()
        );
        Assert.Equal("dump-activations", dumpReport.RootElement.GetProperty("verb").GetString());
        foreach (string role in new[] { "backward_output", "gradient_snapshot" })
        {
            Assert.Equal(File.ReadAllBytes(ordinary.OutputPath(role)), File.ReadAllBytes(cached.OutputPath(role)));
            Assert.Equal(File.ReadAllBytes(ordinary.OutputPath(role)), File.ReadAllBytes(replay.OutputPath(role)));
        }

        using JsonDocument cacheReport = JsonDocument.Parse(File.ReadAllBytes(cached.ReportPath));
        Assert.Equal(
            "backward-from-cache",
            cacheReport
                .RootElement.GetProperty("provenance")
                .GetProperty("snapshots")[0]
                .GetProperty("snapshot_identity")
                .GetProperty("producer_verb")
                .GetString()
        );
    }
}
