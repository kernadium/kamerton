using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.RunnerSupport;

namespace Kamerton.Educational.Runner.Training;

/// <summary>
/// Publishes the native checkpoint's four mutually bound members through one report-last transaction.
/// </summary>
internal static class TrainingStateOutputs
{
    internal static IReadOnlyList<ArtifactReference> Stage(
        ArtifactPublicationTransaction transaction,
        EducationalExecutionCheckpoint checkpoint
    )
    {
        List<ArtifactReference> artifacts = [];
        foreach (ArtifactPublicationTarget output in transaction.PublicationPlan.ExpectedOutputs)
        {
            artifacts.Add(StageMember(transaction, checkpoint, output.Declaration.Name));
        }

        return artifacts;
    }

    internal static ArtifactReference StageMember(
        ArtifactPublicationTransaction transaction,
        EducationalExecutionCheckpoint checkpoint,
        string name
    )
    {
        using Stream source = name switch
        {
            "next_parameters" => checkpoint.OpenParameters(),
            "next_optimizer_state" => checkpoint.OpenOptimizerDescriptor(),
            "next_optimizer_state_tensorpack" => checkpoint.OpenOptimizerState(),
            "next_neuron_reset_ledger" => checkpoint.OpenGenerationLedger(),
            "neuron_reset_event" => new MemoryStream(checkpoint.LastResetEventPayload.ToArray(), writable: false),
            _ => throw new ArgumentException("Unknown next-state output."),
        };
        return transaction.StageOutput(name, source, checked((ulong)source.Length));
    }

    internal static JsonElement Evidence(
        EngineRequest request,
        EducationalExecutionSnapshot before,
        EducationalExecutionSnapshot after,
        IReadOnlyList<ArtifactReference> outputs,
        ulong stepCount = 1
    )
    {
        return stepCount != 0 && after.UpdateCount == checked(before.UpdateCount!.Value + stepCount)
            ? JsonSerializer.SerializeToElement(
                new
                {
                    before = Side(request.Inputs, before, string.Empty),
                    after = Side(outputs, after, "next_"),
                    freeze_selection_artifact_identity = GraphSnapshotBinding.ContentIdentity(
                        request.Inputs.Single(input => input.Name == "freeze_selection")
                    ),
                }
            )
            : throw new InvalidOperationException(
                "The update count must advance exactly once per successful optimizer step."
            );
    }

    private static JsonElement Side(
        IReadOnlyList<ArtifactReference> artifacts,
        EducationalExecutionSnapshot snapshot,
        string prefix
    )
    {
        return JsonSerializer.SerializeToElement(
            new
            {
                parameters = Identity("parameters"),
                optimizer_state_tensorpack = Identity("optimizer_state_tensorpack"),
                optimizer_state = Identity("optimizer_state"),
                neuron_reset_ledger = Identity("neuron_reset_ledger"),
                parameter_generation_id = snapshot.ParameterGenerationId.Value,
                update_count = snapshot.UpdateCount!.Value.ToString(CultureInfo.InvariantCulture),
            }
        );

        JsonElement Identity(string role)
        {
            return GraphSnapshotBinding.ContentIdentity(artifacts.Single(artifact => artifact.Name == prefix + role));
        }
    }
}
