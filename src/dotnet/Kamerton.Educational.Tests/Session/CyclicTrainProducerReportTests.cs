using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Tests.Executions;
using Kamerton.SnapshotArtifacts;
using Xunit;

namespace Kamerton.Educational.Tests.Session;

/// <summary>Cyclic StateProducerReport validation and planted-defect refusal coverage.</summary>
public sealed class CyclicTrainProducerReportTests
{
    private static readonly Dictionary<string, Action<List<ArtifactReference>, JsonObject>> DefectMutators = new(
        StringComparer.Ordinal
    )
    {
        ["duplicate-control"] = (inputs, _) =>
            inputs.Add(SyntheticMetadata(TrainSequenceContract.ControlRole, 106, ProtocolConstants.ContractId)),
        ["bad-control-media"] = (inputs, _) =>
            ReplaceArtifact(inputs, TrainSequenceContract.ControlRole, artifact =>
                artifact with
                {
                    MediaType = "text/plain",
                }
            ),
        ["odd-steps"] = (inputs, _) => inputs.RemoveAll(artifact => artifact.Name == "step_00000002_target"),
        ["bad-step-format"] = (inputs, _) =>
            ReplaceArtifact(inputs, "step_00000001_input", artifact =>
                artifact with
                {
                    MediaType = "application/json",
                }
            ),
        ["gap-ordinal"] = (inputs, _) =>
        {
            ReplaceArtifact(inputs, "step_00000002_input", artifact => artifact with { Name = "step_00000003_input" });
            ReplaceArtifact(inputs, "step_00000002_target", artifact =>
                artifact with
                {
                    Name = "step_00000003_target",
                }
            );
        },
        ["duplicate-pair"] = (inputs, _) =>
        {
            ArtifactReference firstInput = inputs.Single(artifact => artifact.Name == "step_00000000_input");
            ArtifactReference firstTarget = inputs.Single(artifact => artifact.Name == "step_00000000_target");
            ReplaceArtifact(inputs, "step_00000001_input", _ => firstInput with { Name = "step_00000001_input" });
            ReplaceArtifact(inputs, "step_00000001_target", _ => firstTarget with { Name = "step_00000001_target" });
        },
        ["zero-advance"] = (_, provenance) => provenance["update_evidence"]!["after"]!["update_count"] = "5",
        ["excessive-advance"] = (inputs, provenance) =>
        {
            provenance["update_evidence"]!["after"]!["update_count"] = (5UL + (ulong)int.MaxValue + 1UL).ToString(
                CultureInfo.InvariantCulture
            );
            JsonObject step = provenance["train_steps"]![0]!.AsObject();
            // (2147483648 - 1) % 3 == 1, so only the 1..int.MaxValue advance guard can reject this report.
            step["step_ordinal"] = "00000001";
            step["input_artifact_identity"] = IdentityNode(
                inputs.Single(artifact => artifact.Name == "step_00000001_input")
            );
            step["target_artifact_identity"] = IdentityNode(
                inputs.Single(artifact => artifact.Name == "step_00000001_target")
            );
        },
        ["two-witnesses"] = (_, provenance) =>
            provenance["train_steps"]!.AsArray().Add(provenance["train_steps"]![0]!.DeepClone()),
        ["wrong-ordinal"] = (_, provenance) => provenance["train_steps"]![0]!["step_ordinal"] = "00000001",
        ["stale-incoming"] = (_, provenance) =>
            provenance["train_steps"]![0]!["incoming_parameter_generation_id"] = Digest(900),
        ["wrong-single-incoming"] = (_, provenance) =>
            provenance["train_steps"]![0]!["incoming_parameter_generation_id"] = Digest(901),
        ["wrong-outgoing"] = (_, provenance) =>
            provenance["train_steps"]![0]!["outgoing_parameter_generation_id"] = Digest(905),
        ["non-string-ordinal"] = (_, provenance) => provenance["train_steps"]![0]!["step_ordinal"] = 0,
        ["inexact-loss"] = (_, provenance) => provenance["train_steps"]![0]!["loss"] = 0.1,
    };

    /// <summary>Cyclic StateProducerReport admits valid single-step and wrapped multi-step witnesses.</summary>
    /// <param name="completed">The completed cyclic step count.</param>
    /// <param name="expectedOrdinal">The expected modulo-K eight-digit step ordinal.</param>
    [Theory]
    [InlineData(1UL, "00000000", Label = "single-step-cyclic-producer")]
    [InlineData(7UL, "00000000", Label = "wrapped-seven-step-cyclic-producer")]
    [InlineData(5UL, "00000001", Label = "wrapped-five-step-cyclic-producer")]
    public void ShouldAdoptUpdatedGenerationWhenCyclicTrainProducerReportIsValid(
        ulong completed,
        string expectedOrdinal
    )
    {
        // Given: A synthetic closed cyclic train producer report with K=3 distinct pairs and valid final witness.
        EngineReport report = BuildReport(pairCount: 3, beforeCount: 10, completed, expectedOrdinal);

        // When: StateProducerReport validates the cyclic train report.
        string adopted = StateProducerReport.UpdatedGeneration(report).Value;

        // Then: The after parameter generation is adopted cleanly.
        Assert.Equal(Digest(902), adopted);
    }

    /// <summary>Planted cyclic producer-report defects fail closed before generation adoption.</summary>
    /// <param name="defect">The cyclic producer defect under test.</param>
    /// <param name="expectedMessage">The exact expected refusal message substring.</param>
    [Theory]
    [InlineData("duplicate-control", "one valid train_sequence_control", Label = "duplicate-control-artifact")]
    [InlineData("bad-control-media", "one valid train_sequence_control", Label = "wrong-control-media")]
    [InlineData("odd-steps", "bounded contiguous input/target pairs", Label = "unpaired-step-input")]
    [InlineData("bad-step-format", "unique TensorPack roles", Label = "non-tensorpack-step-input")]
    [InlineData("gap-ordinal", "contiguous eight-digit step pairs", Label = "gapped-step-ordinal")]
    [InlineData("duplicate-pair", "distinct (input, target) pair identities", Label = "repeated-pair-identity")]
    [InlineData("zero-advance", "advance by 1..2147483647 steps", Label = "zero-update-advance")]
    [InlineData("excessive-advance", "advance by 1..2147483647 steps", Label = "advance-above-int-max")]
    [InlineData("two-witnesses", "exactly one final step witness", Label = "multiple-step-witnesses")]
    [InlineData("wrong-ordinal", "does not match completed step count", Label = "mismatched-final-ordinal")]
    [InlineData("stale-incoming", "transition does not match update evidence", Label = "incoming-equals-before")]
    [InlineData("wrong-single-incoming", "transition does not match update evidence", Label = "bad-single-incoming")]
    [InlineData("wrong-outgoing", "transition does not match update evidence", Label = "outgoing-differs-from-after")]
    [InlineData("non-string-ordinal", "step ordinal must be a string", Label = "numeric-step-ordinal")]
    [InlineData("inexact-loss", "exact binary64 widening", Label = "non-fp32-widened-loss")]
    [InlineData("oversized-pairs", "1..2045 domain", Label = "pair-count-above-2045")]
    public void ShouldRefuseCyclicProducerReportWhenAnyInvariantIsViolated(string defect, string expectedMessage)
    {
        // Given: A valid cyclic producer report mutated by exactly one contract contradiction.
        EngineReport report =
            defect == "oversized-pairs"
                ? BuildReport(2046, 0, 1, "00000000")
                : BuildReport(
                    pairCount: 3,
                    beforeCount: 5,
                    completed: defect == "wrong-single-incoming" ? 1UL : 7UL,
                    expectedOrdinal: "00000000",
                    mutate: DefectMutators[defect]
                );

        // When: StateProducerReport validates the mutated report.
        Exception? failure = Record.Exception(() => StateProducerReport.UpdatedGeneration(report));

        // Then: Typed format or contradiction refusal with the exact guard message blocks adoption.
        Assert.NotNull(failure);
        if (defect == "non-string-ordinal")
        {
            Assert.IsType<JsonException>(failure);
        }
        else
        {
            Assert.IsType<ArgumentException>(failure);
        }
        Assert.Contains(expectedMessage, failure.Message, StringComparison.Ordinal);
    }

    /// <summary>Non-train state producers carrying train_sequence_control are refused before adoption.</summary>
    /// <param name="verb">The non-train state producer verb under test.</param>
    [Theory]
    [InlineData("train-step", Label = "train-step-with-sequence-control")]
    [InlineData("apply-optimizer", Label = "apply-optimizer-with-sequence-control")]
    public void ShouldRefuseNonTrainProducerReportWhenTrainSequenceControlIsPresent(string verb)
    {
        // Given: A state producer report for a non-train verb carrying a forged train_sequence_control input.
        EngineReport report = BuildReport(
            pairCount: 1,
            beforeCount: 0,
            completed: 1,
            expectedOrdinal: "00000000",
            verb: verb
        );

        // When: StateProducerReport validates the report.
        ArgumentException failure = Assert.Throws<ArgumentException>(() =>
            StateProducerReport.UpdatedGeneration(report)
        );

        // Then: The forged control input is refused with the exact non-train producer guard.
        Assert.Contains(
            "Non-train state producer cannot carry train_sequence_control.",
            failure.Message,
            StringComparison.Ordinal
        );
    }

    internal static ArtifactReference SyntheticArtifact(string name, int seed)
    {
        return new ArtifactReference(
            name,
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            name + ".bin",
            (64 + seed).ToString(CultureInfo.InvariantCulture),
            Digest(seed)
        );
    }

    private static EngineReport BuildReport(
        int pairCount,
        ulong beforeCount,
        ulong completed,
        string expectedOrdinal,
        Action<List<ArtifactReference>, JsonObject>? mutate = null,
        string verb = "train"
    )
    {
        List<ArtifactReference> inputs = BuildInputs(pairCount);
        List<ArtifactReference> outputs =
        [
            SyntheticArtifact("next_parameters", 300),
            SyntheticMetadata("next_optimizer_state", 301, "kamerton:optimizer_state:1.0"),
            SyntheticArtifact("next_optimizer_state_tensorpack", 302),
            SyntheticMetadata("next_neuron_reset_ledger", 303, "kamerton:optimizer_state:1.0"),
        ];

        string beforeGen = Digest(900);
        string middleGen = Digest(901);
        string afterGen = Digest(902);
        int finalIndex = checked((int)((completed - 1) % (ulong)Math.Max(1, pairCount)));
        string finalOrdinal = finalIndex.ToString("D8", CultureInfo.InvariantCulture);
        JsonObject witness = new()
        {
            ["step_ordinal"] = expectedOrdinal,
            ["input_artifact_identity"] = IdentityNode(
                inputs.Single(artifact => artifact.Name == "step_" + finalOrdinal + "_input")
            ),
            ["target_artifact_identity"] = IdentityNode(
                inputs.Single(artifact => artifact.Name == "step_" + finalOrdinal + "_target")
            ),
            ["loss"] = 0.5,
            ["incoming_parameter_generation_id"] = completed == 1 ? beforeGen : middleGen,
            ["outgoing_parameter_generation_id"] = afterGen,
        };
        JsonObject provenance = new()
        {
            ["snapshots"] = new JsonArray(),
            ["selftest"] = null,
            ["source_state_configuration_sha256"] = Digest(903),
            ["update_evidence"] = new JsonObject
            {
                ["before"] = SideNode(inputs, string.Empty, beforeGen, beforeCount),
                ["after"] = SideNode(outputs, "next_", afterGen, beforeCount + completed),
                ["freeze_selection_artifact_identity"] = IdentityNode(
                    inputs.Single(artifact => artifact.Name == "freeze_selection")
                ),
            },
            ["train_steps"] = new JsonArray(witness),
        };
        mutate?.Invoke(inputs, provenance);
        ExecutionConfiguration execution = EducationalExecutionTestContext.Execution(bfloat16: false);
        return new EngineReport(
            ProtocolConstants.ContractId,
            "cyclic-producer-test",
            Digest(904),
            verb,
            ProtocolConstants.SuccessStatus,
            0,
            execution,
            execution,
            inputs,
            outputs,
            null,
            null,
            null,
            JsonSerializer.SerializeToElement(provenance)
        );
    }

    private static List<ArtifactReference> BuildInputs(int pairCount)
    {
        List<ArtifactReference> inputs =
        [
            SyntheticArtifact("parameters", 100),
            SyntheticMetadata("optimizer_state", 101, "kamerton:optimizer_state:1.0"),
            SyntheticArtifact("optimizer_state_tensorpack", 102),
            SyntheticMetadata("neuron_reset_ledger", 103, "kamerton:optimizer_state:1.0"),
            SyntheticMetadata("freeze_selection", 104, ProtocolConstants.ContractId),
            SyntheticMetadata(TrainSequenceContract.ControlRole, 105, ProtocolConstants.ContractId),
        ];
        for (int index = 0; index < pairCount; index++)
        {
            string ordinal = index.ToString("D8", CultureInfo.InvariantCulture);
            inputs.Add(SyntheticArtifact("step_" + ordinal + "_input", 200 + index * 2));
            inputs.Add(SyntheticArtifact("step_" + ordinal + "_target", 201 + index * 2));
        }
        return inputs;
    }

    private static void ReplaceArtifact(
        List<ArtifactReference> inputs,
        string name,
        Func<ArtifactReference, ArtifactReference> update
    )
    {
        int index = inputs.FindIndex(artifact => artifact.Name == name);
        inputs[index] = update(inputs[index]);
    }

    private static JsonObject SideNode(
        IReadOnlyList<ArtifactReference> artifacts,
        string prefix,
        string generation,
        ulong updateCount
    )
    {
        return new JsonObject
        {
            ["parameters"] = IdentityNode(artifacts.Single(artifact => artifact.Name == prefix + "parameters")),
            ["optimizer_state"] = IdentityNode(
                artifacts.Single(artifact => artifact.Name == prefix + "optimizer_state")
            ),
            ["optimizer_state_tensorpack"] = IdentityNode(
                artifacts.Single(artifact => artifact.Name == prefix + "optimizer_state_tensorpack")
            ),
            ["neuron_reset_ledger"] = IdentityNode(
                artifacts.Single(artifact => artifact.Name == prefix + "neuron_reset_ledger")
            ),
            ["parameter_generation_id"] = generation,
            ["update_count"] = updateCount.ToString(CultureInfo.InvariantCulture),
        };
    }

    private static JsonNode IdentityNode(ArtifactReference artifact)
    {
        return JsonNode.Parse(SnapshotArtifactIdentity.Content(artifact).GetRawText())!;
    }

    private static ArtifactReference SyntheticMetadata(string name, int seed, string contractId)
    {
        return new ArtifactReference(
            name,
            contractId,
            "application/json",
            name + ".json",
            (32 + seed).ToString(CultureInfo.InvariantCulture),
            Digest(seed)
        );
    }

    private static string Digest(int seed)
    {
        return seed.ToString("x8", CultureInfo.InvariantCulture).PadLeft(64, 'a');
    }
}
