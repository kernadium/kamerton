using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.RunnerSupport.Admission;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.Optimized.Runner;

/// <summary>Engine-owned path admission before shared closed producer-report authentication.</summary>
internal static class OptimizedStateProducerReport
{
    internal static EngineReport Read(string requestPath, ArtifactReference artifact)
    {
        EngineReport report = SnapshotProducerReport.Read(requestPath, artifact);
        SnapshotJson.RequireEqual(
            report.Provenance.GetProperty("selftest"),
            JsonSerializer.SerializeToElement<object?>(null),
            "selftest"
        );
        return report;
    }
}
