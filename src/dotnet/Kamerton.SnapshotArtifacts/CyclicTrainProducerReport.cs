using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;

namespace Kamerton.SnapshotArtifacts;

/// <summary>One ordered (input, target) artifact pair for cyclic train pair-distinctness checks.</summary>
internal readonly record struct CyclicTrainPair(ArtifactReference Input, ArtifactReference Target);

/// <summary>Validates cyclic train_sequence_control producer reports before parameter generation adoption.</summary>
internal static class CyclicTrainProducerReport
{
    // PROTOCOL-001 derives K <= 2045 from MEAS's 4096 retained-file limit minus 6 mandatory inputs: (4096 - 6) / 2.
    internal const int MaximumPairs = 2045;

    internal static void RequireDistinctPairs(
        IReadOnlyList<CyclicTrainPair> pairs,
        string domainErrorMessage,
        string duplicateErrorMessage
    )
    {
        RequirePairCount(pairs.Count, domainErrorMessage);
        RequireUniquePairIdentities(pairs, duplicateErrorMessage);
    }

    private static void RequirePairCount(int pairCount, string domainErrorMessage)
    {
        if (pairCount > MaximumPairs)
        {
            throw new ArgumentException(domainErrorMessage);
        }
    }

    private static void RequireUniquePairIdentities(IReadOnlyList<CyclicTrainPair> pairs, string duplicateErrorMessage)
    {
        HashSet<(string, string, string, string)> seen = [];
        foreach (CyclicTrainPair pair in pairs)
        {
            if (!seen.Add((pair.Input.ByteCount, pair.Input.Sha256, pair.Target.ByteCount, pair.Target.Sha256)))
            {
                throw new ArgumentException(duplicateErrorMessage);
            }
        }
    }

    internal static ulong Require(
        EngineReport report,
        JsonElement evidence,
        JsonElement steps,
        ulong beforeCount,
        ulong afterCount,
        ArtifactReference[] controls
    )
    {
        if (
            controls.Length != 1
            || controls[0].ContractId != ProtocolConstants.ContractId
            || controls[0].MediaType != "application/json"
        )
        {
            throw new ArgumentException("Cyclic train producer requires one valid train_sequence_control artifact.");
        }

        CyclicTrainPair[] pairs = CollectPairs(report.Inputs);
        ulong completed =
            afterCount > beforeCount && afterCount - beforeCount <= int.MaxValue
                ? afterCount - beforeCount
                : throw new ArgumentException("Cyclic train update count must advance by 1..2147483647 steps.");
        if (steps.GetArrayLength() != 1)
        {
            throw new ArgumentException("Cyclic train producer must record exactly one final step witness.");
        }

        JsonElement finalStep = steps[0];
        StateProducerReport.RequireStepWitnessStructure(finalStep);
        int finalOrdinal = checked((int)((completed - 1) % (ulong)pairs.Length));
        string expectedOrdinal = finalOrdinal.ToString("D8", CultureInfo.InvariantCulture);
        if (finalStep.GetProperty("step_ordinal").GetString() != expectedOrdinal)
        {
            throw new ArgumentException("Cyclic train final step ordinal does not match completed step count.");
        }

        SnapshotJson.RequireEqual(
            finalStep.GetProperty("input_artifact_identity"),
            SnapshotArtifactIdentity.Content(pairs[finalOrdinal].Input),
            "train source input"
        );
        SnapshotJson.RequireEqual(
            finalStep.GetProperty("target_artifact_identity"),
            SnapshotArtifactIdentity.Content(pairs[finalOrdinal].Target),
            "train source target"
        );
        RequireGenerations(evidence, finalStep, completed);
        return completed;
    }

    private static CyclicTrainPair[] CollectPairs(IReadOnlyList<ArtifactReference> inputs)
    {
        ArtifactReference[] stepArtifacts =
        [
            .. inputs.Where(input => input.Name.StartsWith("step_", StringComparison.Ordinal)),
        ];
        if (stepArtifacts.Length == 0 || (stepArtifacts.Length & 1) != 0)
        {
            throw new ArgumentException("Cyclic train producer requires bounded contiguous input/target pairs.");
        }

        int pairCount = stepArtifacts.Length / 2;
        RequirePairCount(pairCount, "Cyclic train producer pair count exceeds its 1..2045 domain.");

        Dictionary<string, ArtifactReference> byName = IndexStepArtifacts(stepArtifacts);
        return AssembleDistinctPairs(byName, pairCount);
    }

    private static Dictionary<string, ArtifactReference> IndexStepArtifacts(ArtifactReference[] stepArtifacts)
    {
        Dictionary<string, ArtifactReference> byName = [with(StringComparer.Ordinal)];
        foreach (ArtifactReference artifact in stepArtifacts)
        {
            if (
                artifact.ContractId != "kamerton:tensorpack:1.0"
                || artifact.MediaType != "application/vnd.kamerton.tensorpack.v1"
                || !byName.TryAdd(artifact.Name, artifact)
            )
            {
                throw new ArgumentException("Cyclic train producer step inputs require unique TensorPack roles.");
            }
        }

        return byName;
    }

    private static CyclicTrainPair[] AssembleDistinctPairs(Dictionary<string, ArtifactReference> byName, int pairCount)
    {
        CyclicTrainPair[] pairs = new CyclicTrainPair[pairCount];
        for (int index = 0; index < pairCount; index++)
        {
            string ordinal = index.ToString("D8", CultureInfo.InvariantCulture);
            if (
                !byName.TryGetValue("step_" + ordinal + "_input", out ArtifactReference? input)
                || !byName.TryGetValue("step_" + ordinal + "_target", out ArtifactReference? target)
            )
            {
                throw new ArgumentException("Cyclic train producer requires contiguous eight-digit step pairs.");
            }

            pairs[index] = new CyclicTrainPair(Input: input, Target: target);
        }

        RequireUniquePairIdentities(pairs, "Cyclic train producer requires distinct (input, target) pair identities.");
        return pairs;
    }

    private static void RequireGenerations(JsonElement evidence, JsonElement finalStep, ulong completed)
    {
        string beforeGeneration = evidence.GetProperty("before").GetProperty("parameter_generation_id").GetString()!;
        string afterGeneration = evidence.GetProperty("after").GetProperty("parameter_generation_id").GetString()!;
        string incoming = finalStep.GetProperty("incoming_parameter_generation_id").GetString()!;
        string outgoing = finalStep.GetProperty("outgoing_parameter_generation_id").GetString()!;
        bool validIncoming = completed == 1 ? incoming == beforeGeneration : incoming != beforeGeneration;
        if (!validIncoming || outgoing != afterGeneration || outgoing == incoming)
        {
            throw new ArgumentException("Cyclic train final step transition does not match update evidence.");
        }
    }
}
