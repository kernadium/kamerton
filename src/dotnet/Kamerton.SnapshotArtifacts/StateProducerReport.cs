using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;

namespace Kamerton.SnapshotArtifacts;

/// <summary>
/// Validates the existing update-evidence projection before adopting a produced parameter generation.
/// </summary>
internal static class StateProducerReport
{
    internal static ParameterGenerationId UpdatedGeneration(EngineReport report)
    {
        if (report.Verb is not ("apply-optimizer" or "train-step" or "train"))
        {
            throw new ArgumentException("Parameters require an allowed successful state producer.");
        }
        if (report.Verb != "train" && report.Inputs.Any(input => input.Name == "train_sequence_control"))
        {
            throw new ArgumentException("Non-train state producer cannot carry train_sequence_control.");
        }

        JsonElement evidence = report.Provenance.GetProperty("update_evidence");
        SnapshotJson.RequireFields(evidence, "before", "after", "freeze_selection_artifact_identity");
        ulong beforeCount = RequireSide(evidence.GetProperty("before"), report.Inputs, string.Empty);
        ulong afterCount = RequireSide(evidence.GetProperty("after"), report.Outputs, "next_");
        SnapshotJson.RequireEqual(
            evidence.GetProperty("freeze_selection_artifact_identity"),
            SnapshotArtifactIdentity.Content(Single(report.Inputs, "freeze_selection")),
            "producer freeze authority"
        );
        SnapshotJson.RequireDigest(report.Provenance.GetProperty("source_state_configuration_sha256"));
        JsonElement steps = report.Provenance.GetProperty("train_steps");
        SnapshotJson.RequireArray(steps);
        ulong count = report.Verb == "train" ? RequireTrainSteps(report, evidence, steps, beforeCount, afterCount) : 1;
        string beforeGeneration = evidence.GetProperty("before").GetProperty("parameter_generation_id").GetString()!;
        string afterGeneration = evidence.GetProperty("after").GetProperty("parameter_generation_id").GetString()!;
        bool invalidTransition =
            (report.Verb != "train" && steps.GetArrayLength() != 0)
            || count == 0
            || beforeCount > ulong.MaxValue - count
            || afterCount != beforeCount + count
            || beforeGeneration == afterGeneration;
        return !invalidTransition
            ? ParameterGenerationId.Parse(afterGeneration)
            : throw new ArgumentException(
                "State producer update evidence does not bind its exact successful step count and generation advance."
            );
    }

    internal static ArtifactReference Single(IReadOnlyList<ArtifactReference> artifacts, string name)
    {
        ArtifactReference[] matching = [.. artifacts.Where(artifact => artifact.Name == name)];
        return matching.Length == 1
            ? matching[0]
            : throw new ArgumentException("State producer requires exactly one " + name + " artifact.");
    }

    internal static void RequireMappedIdentity(ArtifactReference current, ArtifactReference produced)
    {
        bool mapped = current.Name
            is "parameters"
                or "optimizer_state"
                or "optimizer_state_tensorpack"
                or "neuron_reset_ledger"
            ? produced.Name == "next_" + current.Name
            : current.Name == "last_reset_event" && produced.Name == "neuron_reset_event";
        if (!mapped)
        {
            throw new ArgumentException(
                "State artifact roles are not an explicitly allowed producer/consumer mapping."
            );
        }

        ArtifactReference relocated = new(
            current.Name,
            produced.ContractId,
            produced.MediaType,
            produced.Path,
            produced.ByteCount,
            produced.Sha256
        );
        SnapshotJson.RequireEqual(
            SnapshotArtifactIdentity.Content(current),
            SnapshotArtifactIdentity.Content(relocated),
            "produced state content"
        );
    }

    private static ulong RequireSide(JsonElement side, IReadOnlyList<ArtifactReference> artifacts, string prefix)
    {
        SnapshotJson.RequireFields(
            side,
            "parameters",
            "optimizer_state",
            "optimizer_state_tensorpack",
            "neuron_reset_ledger",
            "parameter_generation_id",
            "update_count"
        );
        SnapshotJson.RequireDigest(side.GetProperty("parameter_generation_id"));
        foreach (
            string role in new[]
            {
                "parameters",
                "optimizer_state",
                "optimizer_state_tensorpack",
                "neuron_reset_ledger",
            }
        )
        {
            ArtifactReference artifact = Single(artifacts, prefix + role);
            if (role is "parameters" or "optimizer_state_tensorpack")
            {
                if (
                    artifact.ContractId != "kamerton:tensorpack:1.0"
                    || artifact.MediaType != "application/vnd.kamerton.tensorpack.v1"
                )
                {
                    throw new ArgumentException("State producer TensorPack format is invalid.");
                }
            }
            else if (artifact.ContractId != "kamerton:optimizer_state:1.0" || artifact.MediaType != "application/json")
            {
                throw new ArgumentException("State producer descriptor/ledger format is invalid.");
            }

            SnapshotJson.RequireContentIdentity(side.GetProperty(role));
            SnapshotJson.RequireEqual(
                side.GetProperty(role),
                SnapshotArtifactIdentity.Content(artifact),
                "state producer " + role
            );
        }

        JsonElement value = side.GetProperty("update_count");
        string text =
            value.ValueKind == JsonValueKind.String
                ? value.GetString()!
                : throw new JsonException("Update count must be an unsigned decimal string.");
        return
            ulong.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out ulong count)
            && count.ToString(CultureInfo.InvariantCulture) == text
            ? count
            : throw new JsonException("Update count is outside the canonical UINT64 domain.");
    }

    private static ulong RequireTrainSteps(
        EngineReport report,
        JsonElement evidence,
        JsonElement steps,
        ulong beforeCount,
        ulong afterCount
    )
    {
        ArtifactReference[] controls = [.. report.Inputs.Where(input => input.Name == "train_sequence_control")];
        if (controls.Length != 0)
        {
            return CyclicTrainProducerReport.Require(report, evidence, steps, beforeCount, afterCount, controls);
        }

        string previous = evidence.GetProperty("before").GetProperty("parameter_generation_id").GetString()!;
        int ordinal = 0;
        foreach (JsonElement step in steps.EnumerateArray())
        {
            RequireStepWitnessStructure(step);
            string spelling = ordinal.ToString("D8", CultureInfo.InvariantCulture);
            if (
                step.GetProperty("step_ordinal").GetString() != spelling
                || step.GetProperty("incoming_parameter_generation_id").GetString() != previous
                || step.GetProperty("outgoing_parameter_generation_id").GetString() == previous
            )
            {
                throw new ArgumentException("Train producer has a noncontiguous step transition.");
            }

            foreach (string role in new[] { "input", "target" })
            {
                SnapshotJson.RequireEqual(
                    step.GetProperty(role + "_artifact_identity"),
                    SnapshotArtifactIdentity.Content(Single(report.Inputs, "step_" + spelling + "_" + role)),
                    "train source " + role
                );
            }

            previous = step.GetProperty("outgoing_parameter_generation_id").GetString()!;
            ordinal++;
        }

        return previous == evidence.GetProperty("after").GetProperty("parameter_generation_id").GetString()
            ? checked((ulong)ordinal)
            : throw new ArgumentException("Train final generation does not match update evidence.");
    }

    internal static void RequireStepWitnessStructure(JsonElement step)
    {
        SnapshotJson.RequireFields(
            step,
            "step_ordinal",
            "input_artifact_identity",
            "target_artifact_identity",
            "loss",
            "incoming_parameter_generation_id",
            "outgoing_parameter_generation_id"
        );
        if (step.GetProperty("step_ordinal").ValueKind != JsonValueKind.String)
        {
            throw new JsonException("Train step ordinal must be a string.");
        }

        SnapshotJson.RequireDigest(step.GetProperty("incoming_parameter_generation_id"));
        SnapshotJson.RequireDigest(step.GetProperty("outgoing_parameter_generation_id"));
        RequireStoredLoss(step.GetProperty("loss"));
    }

    private static void RequireStoredLoss(JsonElement loss)
    {
        if (
            loss.ValueKind != JsonValueKind.Number
            || !loss.TryGetDouble(out double widened)
            || !double.IsFinite(widened)
        )
        {
            throw new JsonException("Train step loss must encode a finite binary64 number.");
        }

        if (widened != (double)(float)widened)
        {
            throw new ArgumentException(
                "Train step loss must equal the exact binary64 widening of its stored FP32 value."
            );
        }
    }
}
