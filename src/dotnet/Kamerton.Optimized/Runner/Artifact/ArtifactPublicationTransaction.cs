using Kamerton.RunnerSupport;

namespace Kamerton.Optimized.Runner.Artifact;

/// <summary>Binds neutral artifact-transaction mechanics to dotnet_optimized outcome verification.</summary>
internal sealed class ArtifactPublicationTransaction(ArtifactPublicationPlan plan, IStagedArtifactStore store)
    : ArtifactPublicationMechanism(plan, store, OptimizedArtifactReportOutcome.IsSuccess);
