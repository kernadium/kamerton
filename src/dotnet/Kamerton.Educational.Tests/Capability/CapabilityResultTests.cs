using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.V1;
using Xunit;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Verifies complete capability-result structural invariants.</summary>
public sealed class WhenCapabilitiesResultsAreConstructed
{
    /// <summary>Checks the required roster identity never defaults to a missing or malformed digest.</summary>
    /// <param name="digest">One malformed required roster identity.</param>
    [Theory]
    [InlineData(null, Label = "missing-digest")]
    [InlineData("", Label = "empty-digest")]
    [InlineData("abcd", Label = "short-digest")]
    [InlineData("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA", Label = "uppercase-digest")]
    public void ShouldRejectWhenDeclaredRosterDigestIsMalformed(string? digest)
    {
        // Given: Otherwise valid empty capability lists and an invalid required digest
        // When: The strict five-field result is constructed
        Exception? error = Record.Exception(() =>
            new CapabilitiesResult(ProtocolConstants.ContractId, [], [], digest!, [])
        );

        // Then: No default, null or noncanonical hash can become a success envelope
        Assert.IsAssignableFrom<ArgumentException>(error);
    }

    /// <summary>Proves a complete scalar-route result is admitted and detached.</summary>
    [Fact]
    public void ShouldCaptureCompleteListsWhenResultIsValid()
    {
        // Given: Mutable complete device and predicate collections
        CapabilityDeviceKey key = CapabilityResultTestData.CreateDeviceKey();
        CapabilityEvidenceReference evidence = CapabilityResultTestData.CreateRuntimeEvidence(key);
        List<CapabilityDeviceRow> devices =
        [
            new(key, CapabilityResultTestData.CreateTopology(evidence), CapabilityResultTestData.CreateDtypes(), []),
        ];
        List<CapabilityPredicateRow> predicates = CapabilityResultTestData.CreatePredicates(key);

        // When: The result validates and the caller mutates both source lists
        CapabilitiesResult result = new(
            ProtocolConstants.ContractId,
            devices,
            predicates,
            CapabilityResultTestData.Sha256,
            []
        );
        devices.Clear();
        predicates.Clear();

        // Then: The admitted result retains complete immutable snapshots
        Assert.Single(result.DeviceRows);
        Assert.Equal(9, result.PredicateRows.Count);
        Assert.Equal(["bf16", "fp32"], result.DeviceRows[0].DtypeCapabilities.Select(row => row.Dtype));
    }

    /// <summary>Proves the protocol identity owns the dtype denominator.</summary>
    [Fact]
    public void ShouldRejectWhenDtypeDenominatorIdentityDiffers()
    {
        // Given: An empty result with a different denominator identity
        static void Construct()
        {
            _ = new CapabilitiesResult("other:contract:1.0", [], [], CapabilityResultTestData.Sha256, []);
        }

        // When: The result is constructed
        ArgumentException error = Assert.Throws<ArgumentException>(Construct);

        // Then: Validation rejects the foreign denominator
        Assert.Contains("denominator", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Proves both dtype rows are mandatory in exact order.</summary>
    [Fact]
    public void ShouldRejectWhenDtypeRowsAreReordered()
    {
        // Given: A complete row set with fp32 preceding bf16
        DtypeCapabilityRow[] reordered = [new("fp32", true, false, false), new("bf16", true, false, false)];

        // When: The containing result is validated
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            CapabilityResultTestData.CreateResult(reordered)
        );

        // Then: Canonical denominator order is enforced
        Assert.Contains("bf16, fp32", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Proves the presentation row cannot disagree with predicate truth.</summary>
    [Fact]
    public void ShouldRejectWhenDtypeBooleanDiffersFromPredicateRow()
    {
        // Given: bf16 library acceleration presented true while its predicate remains false
        DtypeCapabilityRow[] disagreement = [new("bf16", true, true, false), new("fp32", true, false, false)];

        // When: The exact equality joins are validated
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            CapabilityResultTestData.CreateResult(disagreement)
        );

        // Then: The disagreement is rejected
        Assert.Contains("dtype field", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Proves predicate rows use complete-device then predicate ordinal order.</summary>
    [Fact]
    public void ShouldRejectWhenPredicateRowsAreReordered()
    {
        // Given: One valid device row and its predicate rows in reverse order
        CapabilityDeviceKey key = CapabilityResultTestData.CreateDeviceKey();
        CapabilityEvidenceReference evidence = CapabilityResultTestData.CreateRuntimeEvidence(key);
        CapabilityDeviceRow device = new(
            key,
            CapabilityResultTestData.CreateTopology(evidence),
            CapabilityResultTestData.CreateDtypes(),
            []
        );
        List<CapabilityPredicateRow> predicates = CapabilityResultTestData.CreatePredicates(key);
        predicates.Reverse();

        // When: The result validates canonical order
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            new CapabilitiesResult(
                ProtocolConstants.ContractId,
                [device],
                predicates,
                CapabilityResultTestData.Sha256,
                []
            )
        );

        // Then: Noncanonical predicate order is rejected
        Assert.Contains("ascending ordinal", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Proves device rows use complete-key ordinal order.</summary>
    [Fact]
    public void ShouldRejectWhenDeviceRowsAreReordered()
    {
        // Given: Two device rows in descending device_id order
        CapabilityDeviceRow later = CapabilityResultTestData.CreateDeviceRow(
            CapabilityResultTestData.CreateDeviceKey("host_cpu_b")
        );
        CapabilityDeviceRow earlier = CapabilityResultTestData.CreateDeviceRow(
            CapabilityResultTestData.CreateDeviceKey("host_cpu_a")
        );

        // When: The result validates canonical complete-key order
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            new CapabilitiesResult(
                ProtocolConstants.ContractId,
                [later, earlier],
                [],
                CapabilityResultTestData.Sha256,
                []
            )
        );

        // Then: Descending device order is rejected before predicate joins
        Assert.Contains("ascending ordinal", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Proves runtime evidence cannot name another device.</summary>
    [Fact]
    public void ShouldRejectWhenRuntimeEvidenceUsesDifferentDeviceKey()
    {
        // Given: One predicate whose executed device identity differs by device_id
        string predicateId = CapabilityRegistry
            .PredicateRegistrations.First(row =>
                row.ProviderRouteId == CapabilityRegistry.DotNetEducationalStrictScalarSemantics.ProviderRouteId
                && row.EvaluationClassification == "runtime_query"
            )
            .PredicateId;

        // When: The result validates evidence joins
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            CapabilityResultTestData.CreateResult(mismatchedEvidencePredicateId: predicateId)
        );

        // Then: Exact complete-device equality is enforced
        Assert.Contains("executed device key", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    /// <summary>Proves predicate evidence uses its registration-owned provenance class.</summary>
    [Fact]
    public void ShouldRejectWhenPredicateEvidenceClassDiffersFromRegistration()
    {
        // Given: A runtime-query predicate row replaced with measured-target evidence
        CapabilityDeviceKey key = CapabilityResultTestData.CreateDeviceKey();
        CapabilityDeviceRow device = CapabilityResultTestData.CreateDeviceRow(key);
        List<CapabilityPredicateRow> predicates = CapabilityResultTestData.CreatePredicates(key);
        int index = predicates.FindIndex(row =>
            CapabilityRegistry.PredicateRegistrations.Any(registration =>
                registration.PredicateId == row.PredicateId && registration.EvaluationClassification == "runtime_query"
            )
        );
        CapabilityPredicateRow selected = predicates[index];
        CapabilityEvidenceReference measured = CapabilityEvidenceReference.MeasuredForNamedTarget(
            "evidence/measured.json",
            "application/json",
            "1",
            CapabilityResultTestData.Sha256,
            "/value",
            ["measurement-probe"],
            CapabilityResultTestData.Sha256,
            "target",
            "measurement",
            "owner",
            "2030-01-02T03:04:05Z",
            "debt_entry"
        );
        predicates[index] = new CapabilityPredicateRow(key, selected.PredicateId, selected.PredicateValue, measured);

        // When: The result validates predicate evidence classifications
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            new CapabilitiesResult(
                ProtocolConstants.ContractId,
                [device],
                predicates,
                CapabilityResultTestData.Sha256,
                []
            )
        );

        // Then: The registration-owned runtime-query class is enforced
        Assert.Contains("registration classification", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Proves native matrix truth requires one claimed matrix route.</summary>
    [Fact]
    public void ShouldRejectWhenNativeMatrixTruthHasNoClaimedRoute()
    {
        // Given: A bf16 native-matrix presentation with no instruction routes
        IReadOnlyList<DtypeCapabilityRow> dtypes = CapabilityResultTestData.CreateDtypes(nativeMatrixCore: true);

        // When: Result validation reaches instruction-route equality
        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            CapabilityResultTestData.CreateResult(dtypes, nativeMatrixPredicateDtype: "bf16")
        );

        // Then: A true native-matrix fact cannot omit its claimed route
        Assert.Contains("Native matrix capability", error.Message, StringComparison.Ordinal);
    }
}
