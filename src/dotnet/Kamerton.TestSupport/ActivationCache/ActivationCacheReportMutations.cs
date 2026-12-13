using System;
using System.Text.Json.Nodes;

namespace Kamerton.TestSupport.ActivationCache;

/// <summary>Named faults applied to a cache producer report and its snapshot.</summary>
internal static class ActivationCacheReportMutations
{
    internal static void Mutate(JsonObject report, string mutation)
    {
        switch (mutation)
        {
            case "version":
                report["contract_id"] = "kamerton:engine_protocol:99.0";
                break;
            case "producer-verb":
                report["verb"] = "dump-activations";
                break;
            case "build":
                report["provenance"]!["snapshots"]![0]!["producer_identity"]!["build_artifacts"]!["files"]![0]![
                    "sha256"
                ] = new string('0', 64);
                break;
            case "engine":
                MutateExecution(report, "engine_id", "other");
                break;
            case "storage":
                MutateExecution(report, "storage_dtype", "bf16");
                break;
            case "parameter-inventory":
                MutateDigest(report, "parameter_inventory_sha256");
                break;
            case "protocol-semantic":
                MutateMeaning(report, "protocol_versions", "engine");
                break;
            case "graph-semantic":
                MutateMeaning(report, "spec_versions", "graph");
                break;
            case "cache-format":
                MutateMeaning(report, "file_format_versions", "activation_cache");
                break;
            default:
                MutateSnapshot(report["provenance"]!["snapshots"]![0]!, mutation);
                break;
        }
    }

    private static void MutateMeaning(JsonObject report, string category, string key)
    {
        report["provenance"]!["snapshots"]![0]![category]![key] = "foreign_meaning_v1";
    }

    private static void MutateDigest(JsonObject report, string field)
    {
        report["provenance"]!["snapshots"]![0]![field] = new string('0', 64);
    }

    private static void MutateExecution(JsonObject report, string field, string value)
    {
        foreach (string name in new[] { "requested_execution", "resolved_execution" })
        {
            report[name]![field] = value;
            report["provenance"]!["snapshots"]![0]!["execution_identities"]![name]![field] = value;
        }
    }

    private static void MutateSnapshot(JsonNode snapshot, string mutation)
    {
        switch (mutation)
        {
            case "snapshot-type":
                snapshot["snapshot_identity"]!["type"] = 7;
                break;
            case "input-name":
                snapshot["input_artifact_identities"]![0]!["name"] = null;
                break;
            case "inventory":
                snapshot["payload_inventory_identity"]!["records_sha256"] = new string('0', 64);
                break;
            case "execution":
                snapshot["execution_identities"]!["resolved_execution"]!["engine_id"] = "other";
                break;
            case "producer":
                snapshot["producer_identity"]!["source"]!["commit"] = new string('3', 40);
                break;
            case "configuration":
                snapshot["configuration_sha256"] = new string('0', 64);
                break;
            case "generation":
                snapshot["parameter_generation_id"] = new string('3', 64);
                break;
            case "fingerprint":
                snapshot["parameter_fingerprint_sha256"] = new string('0', 64);
                break;
            default:
                throw new ArgumentException("Unknown cache mutation.");
        }
    }
}
