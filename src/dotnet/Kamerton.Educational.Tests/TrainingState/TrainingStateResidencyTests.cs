using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Tests.Capability;
using Kamerton.Educational.Tests.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.Educational.Tests.TrainingState;

/// <summary>Checks the shared residency representation against an authenticated synthetic route denominator.</summary>
public sealed class WhenTrainingStateResidencyIsRead
{
    private static readonly JsonSerializerOptions ReaderOptions = new()
    {
        UnmappedMemberHandling = System.Text.Json.Serialization.JsonUnmappedMemberHandling.Disallow,
        RespectNullableAnnotations = true,
        RespectRequiredConstructorParameters = true,
    };

    /// <summary>Both declared implementation states preserve complete identities and exact route order.</summary>
    /// <param name="status">The admitted implementation status.</param>
    [Theory]
    [InlineData("implemented", Label = "implemented")]
    [InlineData("not_started", Label = "not-started")]
    public void ShouldRetainEveryRouteWhenTheClosedDeclarationMatchesItsRoster(string status)
    {
        // Given: The existing authenticated synthetic roster, not shipped fixture evidence
        DeclaredSelftestRoster roster = DeclaredSelftestRosterTests.CreateAuthenticatedControl();
        TrainingStateResidencyRow[] rows =
        [
            .. roster.AdmittedRoutes.Select(route => new TrainingStateResidencyRow(route, status)),
        ];
        byte[] bytes = ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(rows));

        // When: The shared current-format reader validates the full route denominator
        IReadOnlyList<TrainingStateResidencyRow> read = Read(bytes, roster.AdmittedRoutes);

        // Then: All exact execution fields and the status survive without inferred routes
        Assert.Equal(roster.AdmittedRoutes, read.Select(row => row.ResolvedExecution));
        Assert.All(read, row => Assert.Equal(status, row.Status));
        Assert.Equal(bytes, ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(read)));
    }

    /// <summary>
    /// Malformed shape, forbidden status, incomplete identities and missing/duplicate/reordered routes fail closed.
    /// </summary>
    /// <param name="mutation">One isolated wire defect.</param>
    [Theory]
    [InlineData("null", Label = "null-array")]
    [InlineData("null-row", Label = "null-row")]
    [InlineData("empty", Label = "missing-all-routes")]
    [InlineData("missing", Label = "missing-one-route")]
    [InlineData("duplicate", Label = "duplicate-route")]
    [InlineData("reordered", Label = "reordered-routes")]
    [InlineData("extra", Label = "extra-route")]
    [InlineData("unknown", Label = "unknown-row-field")]
    [InlineData("missing-status", Label = "missing-status")]
    [InlineData("numeric-status", Label = "numeric-status")]
    [InlineData("not_applicable", Label = "forbidden-not-applicable")]
    [InlineData("will_not", Label = "forbidden-will-not")]
    [InlineData("null-route", Label = "null-route")]
    [InlineData("route-field", Label = "missing-execution-field")]
    public void ShouldRejectWhenResidencyShapeOrDenominatorDiffers(string mutation)
    {
        // Given: A valid synthetic full-roster declaration with exactly one defect
        DeclaredSelftestRoster roster = DeclaredSelftestRosterTests.CreateAuthenticatedControl();
        JsonArray rows =
        [
            with([
                .. roster.AdmittedRoutes.Select(route =>
                    JsonSerializer.SerializeToNode(new TrainingStateResidencyRow(route, "implemented"))
                ),
            ]),
        ];
        if (!MutateDenominator(mutation, ref rows, roster))
        {
            MutateRow(mutation, rows[0]!.AsObject());
        }
        byte[] bytes = JsonSerializer.SerializeToUtf8Bytes(mutation == "null" ? null : rows);

        // When: The current-format residency reader consumes the defective evidence
        Exception? error = Record.Exception(() => Read(bytes, roster.AdmittedRoutes));

        // Then: No missing property, unsupported state or altered route is silently admitted
        Assert.True(error is JsonException or ArgumentException, error?.ToString());
    }

    private static bool MutateDenominator(string mutation, ref JsonArray rows, DeclaredSelftestRoster roster)
    {
        switch (mutation)
        {
            case "null":
                break;
            case "null-row":
                rows[0] = null;
                break;
            case "empty":
                rows.Clear();
                break;
            case "missing":
                rows.RemoveAt(0);
                break;
            case "duplicate":
                rows.Add(rows[0]!.DeepClone());
                break;
            case "reordered":
                rows = [with([.. rows.Reverse().Select(row => row!.DeepClone())])];
                break;
            case "extra":
                rows.Add(
                    JsonSerializer.SerializeToNode(
                        new TrainingStateResidencyRow(
                            roster.AdmittedRoutes[0] with
                            {
                                DeviceId = "another_device",
                            },
                            "implemented"
                        )
                    )
                );
                break;
            default:
                return false;
        }
        return true;
    }

    // Test-only contract projection for adjacent wire controls; production has no standalone residency decoder API.
    internal static IReadOnlyList<TrainingStateResidencyRow> Read(
        byte[] bytes,
        IReadOnlyList<ExecutionConfiguration> admittedRoutes
    )
    {
        TrainingStateResidencyRow[] rows = JsonSerializer.Deserialize<TrainingStateResidencyRow[]>(bytes, ReaderOptions)
            ?? throw new JsonException("Training residency must be a JSON array.");
        ExecutionConfiguration[] expected =
        [
            .. admittedRoutes.OrderBy(
                route => ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(route)),
                StringComparer.Ordinal
            ),
        ];
        return
            rows.Any(row => row is null)
            || !rows.Select(row => row.ResolvedExecution).SequenceEqual(expected)
            || expected.Distinct().Count() != expected.Length
            ? throw new ArgumentException("Training residency differs from the authenticated test denominator.")
            : rows;
    }

    private static void MutateRow(string mutation, JsonObject row)
    {
        switch (mutation)
        {
            case "unknown":
                row["unknown"] = true;
                break;
            case "missing-status":
                row.Remove("status");
                break;
            case "numeric-status":
                row["status"] = 1;
                break;
            case "not_applicable":
            case "will_not":
                row["status"] = mutation;
                break;
            case "null-route":
                row["resolved_execution"] = null;
                break;
            case "route-field":
                row["resolved_execution"]!.AsObject().Remove("device_id");
                break;
            default:
                throw new ArgumentException("Unknown residency mutation.");
        }
    }

    /// <summary>The result captures caller-owned residency lists and rejects null or reordered declarations.</summary>
    [Fact]
    public void ShouldCaptureRowsAndRejectInvalidOrderWhenTheResultIsConstructed()
    {
        // Given: Ordered complete routes with a mutable residency list
        DeclaredSelftestRoster roster = DeclaredSelftestRosterTests.CreateAuthenticatedControl();
        List<TrainingStateResidencyRow> rows =
        [
            .. roster.AdmittedRoutes.Select(route => new TrainingStateResidencyRow(route, "implemented")),
        ];
        CapabilitiesResult device = CapabilityResultTestData.CreateResult();

        // When: The result snapshots those rows and the caller clears its list
        CapabilitiesResult result = new(
            ProtocolConstants.ContractId,
            device.DeviceRows,
            device.PredicateRows,
            roster.Sha256,
            rows
        );
        rows.Clear();

        // Then: The captured denominator survives, while null and noncanonical order are rejected
        Assert.Equal(roster.AdmittedRoutes.Count, result.TrainingStateResidency.Count);
        Assert.ThrowsAny<ArgumentException>(() =>
            new CapabilitiesResult(ProtocolConstants.ContractId, [], [], roster.Sha256, null!)
        );
        Assert.Throws<ArgumentException>(() =>
            new CapabilitiesResult(
                ProtocolConstants.ContractId,
                device.DeviceRows,
                device.PredicateRows,
                roster.Sha256,
                [.. result.TrainingStateResidency.Reverse()]
            )
        );
        Assert.Throws<ArgumentException>(() =>
            new CapabilitiesResult(
                ProtocolConstants.ContractId,
                device.DeviceRows,
                device.PredicateRows,
                roster.Sha256,
                [
                    new TrainingStateResidencyRow(
                        roster.AdmittedRoutes[0] with
                        {
                            EngineId = "foreign_engine",
                        },
                        "implemented"
                    ),
                ]
            )
        );
    }
}
