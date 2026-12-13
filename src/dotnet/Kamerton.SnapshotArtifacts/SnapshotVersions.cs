using System.Text.Json;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.SnapshotArtifacts;

/// <summary>The actual native snapshot consumption projection of the common declaration.</summary>
internal sealed class SnapshotVersions
{
    private readonly ConsumedVersions meanings;

    private SnapshotVersions(ConsumedVersions meanings)
    {
        this.meanings = meanings;
    }

    internal JsonElement SpecVersions => meanings.SpecVersions;
    internal JsonElement FileFormatVersions => meanings.FileFormatVersions;
    internal JsonElement ProtocolVersions => meanings.ProtocolVersions;

    internal static SnapshotVersions ReadEmbedded(OptimizerVariant? variant = null)
    {
        if (variant is OptimizerVariant selected && OptimizerVariantContract.IsMuon(selected))
        {
            string codec = selected == OptimizerVariant.MuonHybrid32 ? "optimizer_muon_fp32" : "optimizer_muon_q8";
            return new SnapshotVersions(
                ConsumedVersions
                    .ReadMuon(selected)
                    .Project(
                        [
                            "graph",
                            "initialization",
                            "optimizer_age",
                            "optimizer_algorithm",
                            "optimizer_role_assignment",
                            "parameter_roles",
                            "neuron_reset_prng",
                            "update_cohorts",
                        ],
                        [
                            "activation_cache",
                            "case_manifest",
                            "configuration",
                            "diagnostic_capture",
                            "gradient_snapshot",
                            "initialization_record",
                            "optimizer_fp32",
                            codec,
                            "optimizer_state",
                            "neuron_reset_event",
                            "neuron_reset_generation_ledger",
                            "tensorpack",
                        ],
                        ["engine"]
                    )
            );
        }
        return new SnapshotVersions(
            ConsumedVersions
                .ReadCore()
                .Project(
                    [
                        "graph",
                        "initialization",
                        "optimizer_age",
                        "parameter_roles",
                        "neuron_reset_prng",
                        "update_cohorts",
                    ],
                    [
                        "activation_cache",
                        "case_manifest",
                        "configuration",
                        "diagnostic_capture",
                        "gradient_snapshot",
                        "initialization_record",
                        "optimizer_fp32",
                        "optimizer_q8",
                        "optimizer_state",
                        "neuron_reset_event",
                        "neuron_reset_generation_ledger",
                        "tensorpack",
                    ],
                    ["engine"]
                )
        );
    }

    internal static SnapshotVersions FromPayload(byte[] payload)
    {
        return new SnapshotVersions(ConsumedVersions.FromPayload(payload));
    }

    internal void RequireCompatible(JsonElement record)
    {
        ConsumedVersions.FromRecord(record).RequireExact(meanings);
    }

    internal void RequireGenerationCompatible(JsonElement record)
    {
        meanings.RequireConsumed(record);
    }
}
