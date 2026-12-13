using System;
using System.IO;
using System.Linq;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Tests.Forward;

namespace Kamerton.Optimized.Tests.Train;

/// <summary>Named faults applied to a multi-step train request, its step pairs and its state records.</summary>
internal static class OptimizedTrainRequestMutations
{
    internal static void Mutate(OptimizedTrainProcessContext context, string mutation)
    {
        JsonArray inputs = context.Process.Request["inputs"]!.AsArray();
        JsonArray outputs = context.Process.Request["expected_outputs"]!.AsArray();
        JsonNode later = inputs.Single(input => input!["name"]!.GetValue<string>() == "step_00000001_target")!;
        switch (mutation)
        {
            case "empty":
                RemoveSteps(inputs);
                break;
            case "missing-pair":
                inputs.Remove(later);
                break;
            case "duplicate-pair":
                inputs.Add(later.DeepClone());
                break;
            case "missing-freeze":
                inputs.Remove(inputs.Single(input => input!["name"]!.GetValue<string>() == "freeze_selection"));
                break;
            case "missing-state-output":
                outputs.RemoveAt(0);
                break;
            case "step-output":
                context.Process.DeclareOutput("step_00000000_output");
                break;
            case "diagnostics":
                context.Step.WriteArtifact(
                    "diagnostic_capture_selection",
                    "{}"u8.ToArray(),
                    ProtocolConstants.ContractId
                );
                break;
            default:
                MutatePair(context, later, mutation);
                break;
        }
    }

    private static void RemoveSteps(JsonArray inputs)
    {
        foreach (
            JsonNode? input in inputs
                .Where(input => input!["name"]!.GetValue<string>().StartsWith("step_", StringComparison.Ordinal))
                .ToArray()
        )
        {
            inputs.Remove(input);
        }
    }

    private static void MutatePair(OptimizedTrainProcessContext context, JsonNode later, string mutation)
    {
        switch (mutation)
        {
            case "gap":
                later["name"] = "step_00000002_target";
                break;
            case "short":
                later["name"] = "step_0000001_target";
                break;
            case "long":
                later["name"] = "step_000000001_target";
                break;
            case "bare-input":
                later["name"] = "target";
                break;
            case "wrong-contract":
                later["contract_id"] = ProtocolConstants.ContractId;
                later["media_type"] = "application/json";
                break;
            case "stale-later":
                later["sha256"] = new string('0', 64);
                break;
            case "later-shape":
                context.Process.WritePack(
                    "step_00000001_target",
                    [OptimizedForwardProcessContext.Floating("target", [1, 2], [1.0F, 2.0F])]
                );
                break;
            case "record-role" or "record-budget":
                WriteTransportNamedRecord(context, mutation == "record-budget");
                break;
            case "record-name" or "record-crc":
                MutateRecordName(context, mutation == "record-crc");
                break;
            default:
                throw new ArgumentException("Unknown train mutation.", nameof(mutation));
        }
    }

    private static void WriteTransportNamedRecord(OptimizedTrainProcessContext context, bool exceedsBudget)
    {
        string name = exceedsBudget ? new string('a', 128) : "step_00000001_target";
        context.Process.WritePack(
            "step_00000001_target",
            [OptimizedForwardProcessContext.Floating(name, [2, 2], [1.0F, 2.0F, 3.0F, 4.0F])]
        );
    }

    private static void MutateRecordName(OptimizedTrainProcessContext context, bool corrupt)
    {
        const string Role = "step_00000001_target";
        context.Process.WritePack(
            Role,
            [OptimizedForwardProcessContext.Floating("inputs", [2, 2], [1.0F, 2.0F, 3.0F, 4.0F])]
        );
        if (corrupt)
        {
            byte[] bytes = File.ReadAllBytes(Path.Combine(context.Process.DirectoryPath, Role));
            bytes[^1] ^= 1;
            context.Step.WriteArtifact(Role, bytes, "kamerton:tensorpack:1.0");
        }
    }
}
