using System;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.RunnerSupport.Admission;
using Kamerton.SnapshotArtifacts;

namespace Kamerton.Optimized.Runner.Gradient;

/// <summary>Authenticates the supplied closed producer report before interpreting its gradient authority.</summary>
internal static class OptimizedGradientProducerReport
{
    internal static (EngineReport Report, JsonElement Snapshot) Read(string requestPath, ArtifactReference artifact)
    {
        EngineReport report = OptimizedStateProducerReport.Read(requestPath, artifact);
        if (report.Verb is not ("backward" or "backward-from-cache" or "train-step"))
        {
            throw new ArgumentException("Gradient evidence requires a successful backward-phase producer report.");
        }

        if (report.Verb == "train-step")
        {
            SnapshotJson.RequireEqual(
                report.Provenance.GetProperty("train_steps"),
                JsonSerializer.SerializeToElement(Array.Empty<object>()),
                "train_steps"
            );
        }
        else
        {
            SnapshotProducerReport.RequireGraphProvenance(report);
        }

        return (report, AuthenticatedProducerReport.RequireGradientSnapshot(report));
    }
}
