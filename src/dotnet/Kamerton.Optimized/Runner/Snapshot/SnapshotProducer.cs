using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using Kamerton.Optimized.Configuration;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.Optimized.Runner.Snapshot;

/// <summary>Engine-owned producer identity; project inputs come from actual SDK build metadata.</summary>
internal static class SnapshotProducer
{
    private static readonly SnapshotProducerMetadata Metadata = new(
        typeof(SnapshotProducer).Assembly,
        "dotnet_optimized",
        "dotnet_optimized",
        [("dotnet_workers", ProcessorTopology.DefaultWorkerCount.ToString(CultureInfo.InvariantCulture))]
    );

    internal static IReadOnlyList<string> Projects => Metadata.Projects;

    internal static JsonElement ReadActual(SnapshotSourceContext? context)
    {
        return Metadata.ReadActual(context);
    }

    internal static JsonElement ReadSource(SnapshotSourceContext? context)
    {
        return Metadata.ReadSource(context);
    }

    internal static byte[] ReadResource(string suffix)
    {
        return Metadata.ReadResource(suffix);
    }
}
