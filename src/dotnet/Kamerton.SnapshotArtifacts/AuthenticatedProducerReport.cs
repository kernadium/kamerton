using System;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;
using Kamerton.Contracts.V1;

namespace Kamerton.SnapshotArtifacts;

/// <summary>One closed authenticated report decoder shared by native graph-snapshot consumers.</summary>
internal static class AuthenticatedProducerReport
{
    private static readonly JsonSerializerOptions ReaderOptions = new()
    {
        UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
        RespectNullableAnnotations = true,
        RespectRequiredConstructorParameters = true,
    };

    internal static EngineReport Read(byte[] bytes)
    {
        byte[] canonical = ProtocolJson.CanonicalizeNumericalArtifact(bytes);
        using JsonDocument document = JsonDocument.Parse(canonical);
        SnapshotJson.RequireReportShape(document.RootElement);
        EngineReport report = JsonSerializer.Deserialize<EngineReport>(canonical, ReaderOptions)
            ?? throw new JsonException("Snapshot producer report is absent.");
        SnapshotJson.RequireDigest(report.RequestSha256);
        if (report.ContractId != ProtocolConstants.ContractId)
        {
            throw new JsonException("Snapshot producer report has an unsupported persisted contract.");
        }

        SnapshotJson.RequireFields(
            report.Provenance,
            "snapshots",
            "train_steps",
            "selftest",
            "update_evidence",
            "source_state_configuration_sha256"
        );
        if (IsWellFormedFailedProducer(report))
        {
            throw new ArgumentException(
                "A well-formed failed producer has no successful numerical snapshot authority."
            );
        }
        if (
            report.Status != ProtocolConstants.SuccessStatus
            || report.ExitCode != 0
            || report.Error is not null
            || report.Refusal is not null
            || report.Capabilities is not null
        )
        {
            throw new JsonException("Snapshot evidence requires a successful numerical producer report.");
        }

        SnapshotJson.RequireEqual(
            JsonSerializer.SerializeToElement(report.RequestedExecution),
            JsonSerializer.SerializeToElement(report.ResolvedExecution),
            "producer execution resolution"
        );
        return report;
    }

    /// <summary>Validates every snapshot in report order before requiring exactly one gradient snapshot.</summary>
    internal static JsonElement RequireGradientSnapshot(EngineReport report)
    {
        JsonElement snapshots = report.Provenance.GetProperty("snapshots");
        SnapshotJson.RequireArray(snapshots);
        JsonElement[] gradients =
        [
            .. snapshots
                .EnumerateArray()
                .Where(snapshot =>
                {
                    SnapshotJson.RequireSnapshotShape(snapshot);
                    SnapshotJson.RequireEqual(
                        snapshot.GetProperty("execution_identities"),
                        JsonSerializer.SerializeToElement(
                            new
                            {
                                requested_execution = report.RequestedExecution,
                                resolved_execution = report.ResolvedExecution,
                            }
                        ),
                        "producer report execution"
                    );
                    JsonElement type = snapshot.GetProperty("snapshot_identity").GetProperty("type");
                    return type.ValueKind == JsonValueKind.String
                        ? type.GetString() == "gradient_snapshot_v1"
                        : throw new JsonException("Snapshot identity type must be a string.");
                }),
        ];
        return gradients.Length == 1
            ? gradients[0]
            : throw new ArgumentException("Producer must bind exactly one gradient snapshot.");
    }

    private static bool EmptyArray(JsonElement value)
    {
        return value.ValueKind == JsonValueKind.Array && value.GetArrayLength() == 0;
    }

    private static bool IsWellFormedFailedProducer(EngineReport report)
    {
        return report.Status == ProtocolConstants.FailedStatus
            && report.ExitCode == ProtocolConstants.FailedExitCode
            && report.Error is not null
            && HasNoPublishedNumericalAuthority(report);
    }

    private static bool HasNoPublishedNumericalAuthority(EngineReport report)
    {
        return report.Refusal is null
            && report.Capabilities is null
            && report.Outputs.Count == 0
            && EmptyArray(report.Provenance.GetProperty("snapshots"))
            && EmptyArray(report.Provenance.GetProperty("train_steps"))
            && report.Provenance.GetProperty("selftest").ValueKind == JsonValueKind.Null
            && report.Provenance.GetProperty("update_evidence").ValueKind == JsonValueKind.Null;
    }
}
