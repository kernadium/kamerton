using Kamerton.RunnerSupport;

namespace Kamerton.Educational.Runner.Artifact;

/// <summary>Binds neutral artifact-transaction mechanics to dotnet_educational outcome verification.</summary>
internal sealed class ArtifactPublicationTransaction(ArtifactPublicationPlan plan, IStagedArtifactStore store)
    : ArtifactPublicationMechanism(plan, store, ArtifactReportOutcome.IsSuccess);
