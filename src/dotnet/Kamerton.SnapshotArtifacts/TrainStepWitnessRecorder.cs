using System;
using System.Collections.Generic;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;

namespace Kamerton.SnapshotArtifacts;

/// <summary>Whether train provenance retains every step witness or only the final cyclic witness.</summary>
internal enum TrainStepWitnessMode
{
    AllSteps,
    FinalStepOnly,
}

/// <summary>Typed step-transition facts required to serialize one PROTOCOL-001 train_steps witness.</summary>
internal readonly record struct TrainStepWitnessInput(
    string StepOrdinal,
    ArtifactReference Input,
    ArtifactReference Target,
    float Loss,
    ParameterGenerationId IncomingGeneration,
    ParameterGenerationId OutgoingGeneration
);

/// <summary>
/// Records ordinary train_steps provenance witnesses alongside their SnapshotArtifacts structural verifier:
/// all step records for exact-prefix train, or O(1) final-step witness retention for cyclic sessions.
/// </summary>
internal sealed class TrainStepWitnessRecorder(TrainStepWitnessMode mode)
{
    private readonly List<JsonElement> witnesses = [];
    private TrainStepWitnessInput? finalWitness;

    internal void Record(TrainStepWitnessInput witness)
    {
        if (mode == TrainStepWitnessMode.FinalStepOnly)
        {
            finalWitness = witness;
        }
        else
        {
            witnesses.Add(Serialize(witness));
        }
    }

    internal IReadOnlyList<JsonElement> Build()
    {
        if (mode == TrainStepWitnessMode.FinalStepOnly)
        {
            return finalWitness is TrainStepWitnessInput recorded
                ? [Serialize(recorded)]
                : throw new InvalidOperationException("Cyclic train witness requires at least one recorded step.");
        }

        return witnesses;
    }

    private static JsonElement Serialize(TrainStepWitnessInput witness)
    {
        return ProtocolJson.SerializeReportValue(
            new
            {
                step_ordinal = witness.StepOrdinal,
                input_artifact_identity = SnapshotArtifactIdentity.Content(witness.Input),
                target_artifact_identity = SnapshotArtifactIdentity.Content(witness.Target),
                loss = (double)witness.Loss,
                incoming_parameter_generation_id = witness.IncomingGeneration.Value,
                outgoing_parameter_generation_id = witness.OutgoingGeneration.Value,
            }
        );
    }
}
