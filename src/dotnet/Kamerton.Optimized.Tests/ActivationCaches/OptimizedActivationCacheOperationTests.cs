using System.Globalization;
using System.IO;
using System.Text.Json;
using System.Threading.Tasks;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Tests.Forward;
using Kamerton.TestSupport.ActivationCache;
using Xunit;

namespace Kamerton.Optimized.Tests.ActivationCaches;

/// <summary>The shared cache lifecycle tests, run against the optimized engine's real executable.</summary>
public sealed class OptimizedActivationCacheOperationTests : ActivationCacheOperationSuite
{
    internal override ActivationCacheEngine Engine => OptimizedActivationCacheEngine.Instance;

    /// <summary>Verifies snapshot-producing runs record the active physical-core worker count in toolchain.</summary>
    [Fact]
    public async Task ShouldRecordPhysicalCoreWorkerCountWhenForwardProducesSnapshot()
    {
        // Given: A real built dotnet_optimized forward request that publishes an activation-cache snapshot.
        using OptimizedForwardProcessContext producer = new();
        producer.DeclareOutput("activation_cache");

        // When: The shipped executable runs and writes its authenticated producer report.
        await Run(producer);
        using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(producer.ReportPath));
        JsonElement toolchain = report
            .RootElement.GetProperty("provenance")
            .GetProperty("snapshots")[0]
            .GetProperty("producer_identity")
            .GetProperty("toolchain");

        // Then: The sorted producer toolchain records dotnet_workers equal to ProcessorTopology.DefaultWorkerCount.
        JsonElement workerEntry = Assert.Single(toolchain.EnumerateArray(), entry =>
            entry.GetProperty("name").GetString() == "dotnet_workers"
        );
        Assert.Equal(
            ProcessorTopology.DefaultWorkerCount.ToString(CultureInfo.InvariantCulture),
            workerEntry.GetProperty("version").GetString()
        );
    }

    internal static void ConfigureDump(OptimizedForwardProcessContext context, OptimizedForwardProcessContext producer)
    {
        OptimizedActivationCacheEngine.Instance.ConfigureDump(context, producer);
    }

    internal static void ConfigureCached(
        OptimizedForwardProcessContext context,
        OptimizedForwardProcessContext payload,
        OptimizedForwardProcessContext producer
    )
    {
        OptimizedActivationCacheEngine.Instance.ConfigureCached(context, payload, producer);
    }

    internal static Task Run(OptimizedForwardProcessContext context)
    {
        return OptimizedActivationCacheEngine.Instance.RunProducer(context);
    }
}
