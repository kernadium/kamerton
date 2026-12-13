using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Snapshot;
using Kamerton.Educational.Runner.Training;
using Kamerton.RunnerSupport;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner.TrainStep;

/// <summary>Atomic seven-member publication with gradient evidence bound to the incoming generation.</summary>
internal static class TrainStepOutputs
{
    internal static void Publish(
        EngineRequest request,
        string requestSha256,
        ArtifactPublicationPlan plan,
        AdmittedConfiguration configuration,
        ValidatedExecutionConfiguration execution,
        EducationalExecutionSnapshot before,
        EducationalExecutionSnapshot after,
        EducationalExecutionForwardResult forward,
        EducationalExecutionBackwardResult backward,
        EducationalExecutionCheckpoint checkpoint,
        GraphDiagnosticCapture selection,
        string? cacheSha256,
        JsonElement producer,
        SnapshotVersions versions
    )
    {
        using ArtifactPublicationTransaction transaction = new(plan, new FileSystemStagedArtifactStore());
        List<ArtifactReference> outputs = [];
        List<JsonElement> snapshots = [];
        ArtifactReference input = request.Inputs.Single(artifact => artifact.Name == "input");
        ArtifactReference target = request.Inputs.Single(artifact => artifact.Name == "target");
        foreach (OutputDeclaration output in request.ExpectedOutputs)
        {
            if (output.Name.StartsWith("next_", StringComparison.Ordinal))
            {
                outputs.Add(TrainingStateOutputs.StageMember(transaction, checkpoint, output.Name));
                continue;
            }

            TensorPackRecord[] records = GraphOutputRecords.Capture(
                output.Name,
                configuration,
                execution,
                backward,
                selection,
                cacheSha256,
                forward.Output
            );
            SnapshotPayload payload = SnapshotPublication.Stage(transaction, output.Name, records);
            outputs.Add(payload.Artifact);
            JsonElement? snapshot = GraphSnapshotBinding.ForOutput(
                output.Name,
                configuration,
                request,
                execution,
                before,
                input,
                target,
                payload,
                producer,
                versions
            );
            if (snapshot is not null)
            {
                snapshots.Add(snapshot.Value);
            }
        }

        transaction.Commit(
            GraphOperationReport.Create(
                request,
                requestSha256,
                execution,
                ProtocolConstants.SuccessStatus,
                ProtocolConstants.SuccessExitCode,
                outputs,
                null,
                snapshots,
                TrainingStateOutputs.Evidence(request, before, after, outputs),
                before.SourceStateConfigurationSha256
            )
        );
    }
}
