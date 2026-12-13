using System;
using System.Text.Json.Nodes;

namespace Kamerton.Educational.Tests.Selftest;

/// <summary>Named faults applied to an inventory document, its graph templates or its optimizer comparison.</summary>
internal static class SelftestInventoryMutations
{
    internal static void Mutate(JsonObject document, string fault)
    {
        JsonArray templates = document["route_templates"]!.AsArray();
        JsonObject graph = templates[0]!["row"]!["comparison"]!.AsObject();
        JsonObject optimizer = templates[2]!["row"]!["comparison"]!.AsObject();
        if (fault.StartsWith("optimizer-", StringComparison.Ordinal))
        {
            MutateOptimizer(optimizer, fault);
            return;
        }
        if (fault.StartsWith("graph-", StringComparison.Ordinal))
        {
            MutateGraph(graph, fault);
            return;
        }
        switch (fault)
        {
            case "generation":
                document["generation_identity"]!["protocol_versions"]!["engine"] = "unknown_protocol";
                break;
            case "template-order":
                templates[0]!["numeric_mode"] = "fp32";
                break;
            case "template-input":
                templates[0]!["row"]!["input_sha256"] = new string('0', 64);
                break;
            case "template-purpose":
                templates[0]!["row"]!["purpose"] = "other";
                break;
            default:
                throw new ArgumentException("Unknown control.");
        }
    }

    private static void MutateGraph(JsonObject graph, string fault)
    {
        switch (fault)
        {
            case "graph-empty":
                graph["comparisons"] = new JsonArray();
                break;
            case "graph-phase":
                graph["comparisons"]![0]!["phase"] = "other";
                break;
            case "graph-tolerance":
                graph["comparisons"]![0]!["tolerance_decision"]!["decision_id"] = "OTHER-001";
                break;
            case "graph-length":
                graph["comparisons"]![0]!["expected_pack_identity"]!["byte_count"] = "1";
                break;
            case "graph-duplicate":
                graph["comparisons"]!.AsArray().Add(graph["comparisons"]![0]!.DeepClone());
                break;
            default:
                throw new ArgumentException("Unknown control.");
        }
    }

    private static void MutateOptimizer(JsonObject comparison, string fault)
    {
        JsonNode variant = comparison["variants"]![0]!;
        JsonNode step = variant["steps"]![0]!;
        switch (fault)
        {
            case "optimizer-variant":
                comparison["variants"]!.AsArray().RemoveAt(1);
                break;
            case "optimizer-step":
                variant["steps"]!.AsArray().RemoveAt(3);
                break;
            case "optimizer-group":
                step["groups"]!.AsArray().RemoveAt(4);
                break;
            case "optimizer-count":
                step["exact_update_count"] = "0";
                break;
            case "optimizer-state":
                step["expected_state"]!["optimizer_state"]!["path"] = "elsewhere";
                break;
            default:
                throw new ArgumentException("Unknown optimizer control.");
        }
    }
}
