using System;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics;
using Kamerton.Diagnostics.Selftest;
using Kamerton.Educational.Runner.Executions;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.Educational.Tests.Selftest;

/// <summary>Representation-only refusal controls; synthetic failed rows are not numerical qualification.</summary>
public sealed class SelftestReportClosureTests
{
    /// <summary>Each result occupies exactly its declared fixture position and evidence shape.</summary>
    /// <param name="mutation">One malformed roster or row member.</param>
    [Theory]
    [InlineData("order", Label = "reversed-roster-order")]
    [InlineData("duplicate", Label = "duplicate-fixture-id")]
    [InlineData("foreign", Label = "foreign-fixture-id")]
    [InlineData("member", Label = "missing-row-verdict")]
    [InlineData("verdict", Label = "unknown-row-verdict")]
    [InlineData("kind", Label = "wrong-row-comparison-kind")]
    [InlineData("packs", Label = "missing-numerical-pack")]
    [InlineData("results", Label = "missing-numerical-phase")]
    public void ShouldRefuseClosedEvidenceWhenRowRosterOrShapeIsMalformed(string mutation)
    {
        // Given: the existing complete no-evidence shape and a real admitted roster.
        DeclaredSelftestRoster roster = EducationalSelftestExecutionTestData.Roster();
        EngineReport baseline = SelftestReportEvidenceTests.CreateShapeControl(roster);
        JsonObject provenance = JsonNode.Parse(baseline.Provenance.GetRawText())!.AsObject();
        JsonArray rows = provenance["selftest"]!["results"]!.AsArray();
        JsonObject graph = Graph(rows);
        switch (mutation)
        {
            case "order":
                (rows[0], rows[1]) = (rows[1]!.DeepClone(), rows[0]!.DeepClone());
                break;
            case "duplicate":
                rows[1]!["fixture_id"] = rows[0]!["fixture_id"]!.DeepClone();
                break;
            case "foreign":
                rows[0]!["fixture_id"] = "foreign_fixture";
                break;
            case "member":
                rows[0]!.AsObject().Remove("verdict");
                break;
            case "verdict":
                rows[0]!["verdict"] = "unknown";
                break;
            case "kind":
                graph["comparison_kind"] = "exact_bytes";
                break;
            case "packs":
                graph["observed_identity"]!.AsArray().RemoveAt(0);
                break;
            case "results":
                graph["comparison_evidence"]!["results"]!.AsArray().RemoveAt(0);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(mutation));
        }

        // When: the real predicate joins this report to its exact declaration.
        bool admitted = SelftestReportBinding.HasClosedExecutionEvidence(WithProvenance(baseline, provenance), () =>
            roster
        );

        // Then: the malformed row cannot obtain the completed-failure exemption.
        Assert.False(admitted);
    }

    /// <summary>Both requested/resolved equality and the route-specific row suffix are binding.</summary>
    /// <param name="changeRequested">Whether the requested route is also changed.</param>
    [Theory]
    [InlineData(false, Label = "requested-resolved-route-mismatch")]
    [InlineData(true, Label = "different-admitted-route-with-original-rows")]
    public void ShouldRefuseClosedEvidenceWhenResolvedRouteDoesNotMatchCapturedRows(bool changeRequested)
    {
        // Given: an fp32 row closure attributed to the other admitted bf16 route.
        DeclaredSelftestRoster roster = EducationalSelftestExecutionTestData.Roster();
        EngineReport baseline = SelftestReportEvidenceTests.CreateShapeControl(roster);
        ExecutionConfiguration route = EducationalExecution.BFloat16Route;
        EngineReport changed = new(
            baseline.ContractId,
            baseline.RequestId,
            baseline.RequestSha256,
            baseline.Verb,
            baseline.Status,
            baseline.ExitCode,
            changeRequested ? route : baseline.RequestedExecution,
            route,
            baseline.Inputs,
            baseline.Outputs,
            null,
            baseline.Error,
            null,
            baseline.Provenance
        );

        // When: the predicate checks execution identity before accepting the retained row closure.
        bool admitted = SelftestReportBinding.HasClosedExecutionEvidence(changed, () => roster);

        // Then: neither a substituted resolution nor relabelled requested route can claim those rows.
        Assert.False(admitted);
    }

    /// <summary>Payload metadata must remain syntactically valid even on an honestly failed report.</summary>
    /// <param name="field">One required identity member.</param>
    /// <param name="value">One malformed representation of that member.</param>
    [Theory]
    [InlineData("sha256", "ABC", Label = "noncanonical-payload-digest")]
    [InlineData("byte_count", "01", Label = "noncanonical-payload-extent")]
    [InlineData("name", "../foreign", Label = "escaping-payload-role")]
    [InlineData("media_type", "foreign", Label = "malformed-media-type")]
    public void ShouldRefuseClosedEvidenceWhenComparedIdentityIsMalformed(string field, string value)
    {
        // Given: the real complete shape with one malformed numerical observed identity.
        DeclaredSelftestRoster roster = EducationalSelftestExecutionTestData.Roster();
        EngineReport baseline = SelftestReportEvidenceTests.CreateShapeControl(roster);
        JsonObject provenance = JsonNode.Parse(baseline.Provenance.GetRawText())!.AsObject();
        Graph(provenance["selftest"]!["results"]!.AsArray())["observed_identity"]![0]![field] = value;

        // When: the real publication predicate validates every compared content reference.
        bool admitted = SelftestReportBinding.HasClosedExecutionEvidence(WithProvenance(baseline, provenance), () =>
            roster
        );

        // Then: failed or missing numerical evidence cannot excuse malformed identity metadata.
        Assert.False(admitted);
    }

    /// <summary>Finite failed comparisons qualify as complete evidence, but malformed fields do not.</summary>
    /// <param name="mutation">A valid control or one malformed numerical diagnostic.</param>
    [Theory]
    [InlineData("accepted", Label = "complete-finite-failed-comparison")]
    [InlineData("negative", Label = "negative-error-norm")]
    [InlineData("fraction", Label = "fractional-first-violation-index")]
    [InlineData("overflow", Label = "noninteroperable-count")]
    [InlineData("field", Label = "missing-required-numeric-field")]
    [InlineData("status", Label = "failure-labelled-as-pass")]
    [InlineData("comparison", Label = "invalid-comparison-id")]
    [InlineData("reason", Label = "malformed-failure-reason-array")]
    public void ShouldAdmitFailedNumericalEvidenceOnlyWhenDiagnosticsHaveClosedValidFields(string mutation)
    {
        // Given: a synthetic finite failed comparison projected by the real result serializer.
        DeclaredSelftestRoster roster = EducationalSelftestExecutionTestData.Roster();
        EngineReport baseline = SelftestReportEvidenceTests.CreateShapeControl(roster);
        JsonObject provenance = JsonNode.Parse(baseline.Provenance.GetRawText())!.AsObject();
        JsonObject graph = Graph(provenance["selftest"]!["results"]!.AsArray());
        graph["verdict"] = "failed";
        JsonObject result = FailedComparison();
        JsonObject comparison = result["comparisons"]![0]!.AsObject();
        switch (mutation)
        {
            case "accepted":
                break;
            case "negative":
                comparison["error_norm"] = -1.0;
                break;
            case "fraction":
                comparison["first_violating_flat_index"] = 0.5;
                break;
            case "overflow":
                comparison["bf16_mismatch_count"] = 9_007_199_254_740_992UL;
                break;
            case "field":
                comparison.Remove("effective_limit");
                break;
            case "status":
                result["status"] = "pass";
                break;
            case "comparison":
                comparison["comparison_id"] = "invalid comparison";
                break;
            case "reason":
                comparison["failure_reason_ids"] = new JsonArray(3);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(mutation));
        }
        graph["comparison_evidence"]!["results"]![0] = result;

        // When: the real evidence predicate validates the failed row and its full result closure.
        bool admitted = SelftestReportBinding.HasClosedExecutionEvidence(WithProvenance(baseline, provenance), () =>
            roster
        );

        // Then: only the complete control qualifies, without converting a failure into a pass.
        Assert.Equal(mutation == "accepted", admitted);
    }

    /// <summary>Populated elementwise diagnostics require closed coordinate fields and valid numeric domains.</summary>
    /// <param name="mutation">A valid elementwise violation or one malformed field.</param>
    [Theory]
    [InlineData("accepted", Label = "valid-elementwise-violation")]
    [InlineData("negative_limit", Label = "negative-max-abs-limit")]
    [InlineData("negative_index", Label = "negative-element-index")]
    [InlineData("missing_field", Label = "missing-violation-limit")]
    public void ShouldAdmitElementwiseViolationOnlyWhenCoordinateFieldsAreClosedAndValid(string mutation)
    {
        // Given: a failed comparison carrying max_abs_limit and a signed elementwise violation.
        DeclaredSelftestRoster roster = EducationalSelftestExecutionTestData.Roster();
        EngineReport baseline = SelftestReportEvidenceTests.CreateShapeControl(roster);
        JsonObject provenance = JsonNode.Parse(baseline.Provenance.GetRawText())!.AsObject();
        JsonObject graph = Graph(provenance["selftest"]!["results"]!.AsArray());
        graph["verdict"] = "failed";
        JsonObject result = FailedComparison();
        JsonObject comparison = result["comparisons"]![0]!.AsObject();
        comparison["max_abs_limit"] = 0.05;
        JsonObject violation = new()
        {
            ["flat_index"] = 3,
            ["element_index"] = new JsonArray(1, 1),
            ["expected"] = -2.0,
            ["actual"] = -2.5,
            ["absolute_error"] = 0.5,
            ["limit"] = 0.05,
        };
        comparison["elementwise_violation"] = violation;
        switch (mutation)
        {
            case "accepted":
                break;
            case "negative_limit":
                comparison["max_abs_limit"] = -0.05;
                break;
            case "negative_index":
                violation["element_index"] = new JsonArray(1, -1);
                break;
            case "missing_field":
                violation.Remove("limit");
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(mutation));
        }
        graph["comparison_evidence"]!["results"]![0] = result;

        // When: the closed report predicate validates the elementwise fields.
        bool admitted = SelftestReportBinding.HasClosedExecutionEvidence(WithProvenance(baseline, provenance), () =>
            roster
        );

        // Then: only the closed, valid coordinate record is admitted.
        Assert.Equal(mutation == "accepted", admitted);
    }

    /// <summary>No-evidence results retain their closed reason and detail representation.</summary>
    /// <param name="mutation">One malformed missing-evidence result.</param>
    [Theory]
    [InlineData("reason", Label = "unregistered-no-evidence-reason")]
    [InlineData("details", Label = "nonarray-no-evidence-details")]
    [InlineData("missing", Label = "missing-no-evidence-details")]
    public void ShouldRefuseMissingEvidenceWhenReasonOrDetailFieldsAreMalformed(string mutation)
    {
        // Given: a complete no-evidence shape with one malformed structured reason.
        DeclaredSelftestRoster roster = EducationalSelftestExecutionTestData.Roster();
        EngineReport baseline = SelftestReportEvidenceTests.CreateShapeControl(roster);
        JsonObject provenance = JsonNode.Parse(baseline.Provenance.GetRawText())!.AsObject();
        JsonObject result = Graph(provenance["selftest"]!["results"]!.AsArray())["comparison_evidence"]!["results"]![
            0
        ]!.AsObject();
        switch (mutation)
        {
            case "reason":
                result["reason_id"] = "invented_missing_evidence";
                break;
            case "details":
                result["detail_ids"] = 3;
                break;
            case "missing":
                result.Remove("detail_ids");
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(mutation));
        }

        // When: the existing predicate checks that missing-evidence variant.
        bool admitted = SelftestReportBinding.HasClosedExecutionEvidence(WithProvenance(baseline, provenance), () =>
            roster
        );

        // Then: omission, wrong kinds, and invented reason identities cannot substitute for evidence.
        Assert.False(admitted);
    }

    private static JsonObject Graph(JsonArray rows)
    {
        return rows.Single(row =>
                    row!["fixture_id"]!.GetValue<string>().StartsWith("graph_", StringComparison.Ordinal)
                )!
            .AsObject();
    }

    private static EngineReport WithProvenance(EngineReport baseline, JsonObject provenance)
    {
        return new(
            baseline.ContractId,
            baseline.RequestId,
            baseline.RequestSha256,
            baseline.Verb,
            baseline.Status,
            baseline.ExitCode,
            baseline.RequestedExecution,
            baseline.ResolvedExecution,
            baseline.Inputs,
            baseline.Outputs,
            null,
            baseline.Error,
            null,
            JsonSerializer.SerializeToElement(provenance)
        );
    }

    private static JsonObject FailedComparison()
    {
        NumericComparisonDiagnostic diagnostic = new(
            ComparisonId: "shape_control",
            Passed: false,
            Norms: new(
                ReferenceNorm: 1,
                ErrorNorm: 2,
                AbsoluteLimit: 0,
                RelativeLimit: null,
                EffectiveLimit: 0,
                MaximumAbsoluteError: 2,
                MaximumFiniteRelativeError: 2
            ),
            FirstViolatingFlatIndex: 0,
            BFloat16: null,
            FailureReasonIds: new(["normwise_error_exceeds_limit"])
        );
        ToleranceComparisonResult result = new ToleranceComparisonResult.ToleranceComparisonVerdict(
            new([diagnostic]),
            new([])
        );
        return JsonNode.Parse(ToleranceResultJson.Serialize(result))!.AsObject();
    }
}
