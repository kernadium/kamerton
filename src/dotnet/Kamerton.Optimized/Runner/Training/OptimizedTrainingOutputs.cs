using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Snapshot;
using Kamerton.SnapshotArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Runner.Training;

/// <summary>
/// Stages native training members and their existing update evidence through one report-last transaction.
/// </summary>
internal static class OptimizedTrainingOutputs
{
    internal static ArtifactReference StageState(
        ArtifactPublicationTransaction transaction,
        OptimizedExecutionCheckpoint checkpoint,
        string name
    )
    {
        using Stream source = name switch
        {
            "next_parameters" => checkpoint.OpenParameters(),
            "next_optimizer_state" => checkpoint.OpenOptimizerDescriptor(),
            "next_optimizer_state_tensorpack" => checkpoint.OpenOptimizerState(),
            "next_neuron_reset_ledger" => checkpoint.OpenGenerationLedger(),
            _ => throw new ArgumentException("Unknown training state output."),
        };
        return transaction.StageOutput(name, source, checked((ulong)source.Length));
    }

    internal static SnapshotPayload StageGraph<TStorage>(
        ArtifactPublicationTransaction transaction,
        string name,
        OptimizedGraphForwardResult<TStorage> forward,
        OptimizedGraphBackwardResult<TStorage> backward
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return name == "output"
            ? SnapshotPublication.Stage(
                transaction,
                name,
                [new FloatingTensorRecordSource<TStorage>("output", forward.Output)]
            )
            : StageBackward(transaction, name, backward);
    }

    internal static SnapshotPayload StageBackward<TStorage>(
        ArtifactPublicationTransaction transaction,
        string name,
        OptimizedGraphBackwardResult<TStorage> backward
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ITensorPackRecordSource[] records = name switch
        {
            "backward_output" =>
            [
                new FloatingTensorRecordSource<TStorage>("input_gradient", backward.InputGradient),
                new FloatingTensorRecordSource<float>("loss", backward.Loss),
            ],
            "gradient_snapshot" =>
            [
                .. backward.Gradients.Select(entry =>
                    (ITensorPackRecordSource)
                        new FloatingTensorRecordSource<float>(entry.Name.CanonicalName, entry.Tensor)
                ),
            ],
            _ => throw new ArgumentException("Unknown training graph output."),
        };
        return SnapshotPublication.Stage(transaction, name, records);
    }

    internal static JsonElement Evidence<TStorage>(
        EngineRequest request,
        OptimizedTrainingSnapshot<TStorage> before,
        OptimizedTrainingSnapshot<TStorage> after,
        IReadOnlyList<ArtifactReference> outputs,
        ulong stepCount = 1
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return
            stepCount != 0
            && after.OptimizerState.CohortAges.UpdateCount
                == checked(before.OptimizerState.CohortAges.UpdateCount + stepCount)
            ? JsonSerializer.SerializeToElement(
                new
                {
                    before = Side(request.Inputs, before, ""),
                    after = Side(outputs, after, "next_"),
                    freeze_selection_artifact_identity = OptimizedPhaseIdentity.Content(
                        request.Inputs.Single(input => input.Name == "freeze_selection")
                    ),
                }
            )
            : throw new InvalidOperationException(
                "Training update count must advance once per successful native step."
            );
    }

    private static JsonElement Side<TStorage>(
        IReadOnlyList<ArtifactReference> artifacts,
        OptimizedTrainingSnapshot<TStorage> state,
        string prefix
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return JsonSerializer.SerializeToElement(
            new
            {
                parameters = Identity("parameters"),
                optimizer_state_tensorpack = Identity("optimizer_state_tensorpack"),
                optimizer_state = Identity("optimizer_state"),
                neuron_reset_ledger = Identity("neuron_reset_ledger"),
                parameter_generation_id = state.Parameters.ParameterGenerationId.Value,
                update_count = state.OptimizerState.CohortAges.UpdateCount.ToString(CultureInfo.InvariantCulture),
            }
        );

        JsonElement Identity(string role)
        {
            return OptimizedPhaseIdentity.Content(artifacts.Single(artifact => artifact.Name == prefix + role));
        }
    }
}
