using System.Linq;
using System.Text.Json;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Diagnostics;

/// <summary>
/// Consumes the exact retained reviewed envelope catalog; no route is inferred from engine capability or candidate
/// error.
/// </summary>
internal static class RetainedEnvelopeCatalog
{
    internal static ElementaryEnvelopeCatalog Read(RetainedSelftestArtifact artifact)
    {
        using JsonDocument document = RetainedTolerancePlan.Open(artifact, "elementary_envelope_catalog_v1");
        JsonElement payload = document.RootElement.GetProperty("payload");
        SnapshotJson.RequireFields(
            payload,
            "asset_version",
            "catalog_series_id",
            "predecessor_catalog_sha256",
            "routes",
            "tolerance_decision_id"
        );
        JsonElement predecessor = payload.GetProperty("predecessor_catalog_sha256");
        ElementaryEnvelopeCatalog catalog = new(
            SelftestComparisonRecords.Text(payload.GetProperty("asset_version")),
            SelftestComparisonRecords.Text(payload.GetProperty("catalog_series_id")),
            SelftestComparisonRecords.Text(payload.GetProperty("tolerance_decision_id")),
            predecessor.ValueKind == JsonValueKind.Null ? null : SelftestComparisonRecords.Text(predecessor),
            new ComparisonSequence<AdmittedElementaryRoute>(
                payload.GetProperty("routes").EnumerateArray().Select(Route)
            )
        );
        ElementaryRouteValidation.Catalog(catalog);
        return catalog;
    }

    private static AdmittedElementaryRoute Route(JsonElement row)
    {
        SnapshotJson.RequireFields(
            row,
            "catalog_route_id",
            "implementation_identity",
            "function_envelopes",
            "review_evidence"
        );
        return new AdmittedElementaryRoute(
            SelftestComparisonRecords.Text(row.GetProperty("catalog_route_id")),
            SelftestComparisonRecords.Text(row.GetProperty("implementation_identity")),
            new ComparisonSequence<AdmittedFunctionEnvelope>(
                row.GetProperty("function_envelopes").EnumerateArray().Select(Envelope)
            ),
            new ComparisonSequence<EnvelopeReviewEvidence>(
                row.GetProperty("review_evidence").EnumerateArray().Select(Evidence)
            )
        );
    }

    private static AdmittedFunctionEnvelope Envelope(JsonElement row)
    {
        SnapshotJson.RequireFields(row, "evaluation_dtype", "function_family", "maximum_error_ulps");
        return new AdmittedFunctionEnvelope(
            SelftestComparisonRecords.Text(row.GetProperty("function_family")),
            SelftestComparisonRecords.Text(row.GetProperty("evaluation_dtype")),
            ToleranceNumbers.Nonnegative(row.GetProperty("maximum_error_ulps"))
        );
    }

    private static EnvelopeReviewEvidence Evidence(JsonElement row)
    {
        SnapshotJson.RequireFields(row, "evidence_id", "evidence_sha256");
        return new EnvelopeReviewEvidence(
            SelftestComparisonRecords.Text(row.GetProperty("evidence_id")),
            SelftestComparisonRecords.Text(row.GetProperty("evidence_sha256"))
        );
    }
}
