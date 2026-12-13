using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Xunit;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Verifies conditional missing-proof rules and exact same-device dtype joins.</summary>
public sealed class CapabilityMissingProofTests
{
    private const string MissingProof =
        "The executed image has no retained instruction attribution for this dtype question.";

    /// <summary>Proves every dtype question independently admits the exact unknown answer.</summary>
    /// <param name="dtype">One required dtype.</param>
    /// <param name="kind">One of its three independent questions.</param>
    [Theory]
    [InlineData("bf16", "type_present", Label = "bf16-type")]
    [InlineData("bf16", "library_accelerated", Label = "bf16-library")]
    [InlineData("bf16", "native_matrix_core_on_this_device", Label = "bf16-matrix")]
    [InlineData("fp32", "type_present", Label = "fp32-type")]
    [InlineData("fp32", "library_accelerated", Label = "fp32-library")]
    [InlineData("fp32", "native_matrix_core_on_this_device", Label = "fp32-matrix")]
    public void ShouldRetainUnknownAnswerWhenMatchingDtypePredicateNamesMissingProof(string dtype, string kind)
    {
        // Given: A complete result with one dtype question lacking actual proof.
        CapabilityDeviceKey key = CapabilityResultTestData.CreateDeviceKey();
        CapabilityPredicateRegistration registration = DtypeRegistration(dtype, kind);
        List<CapabilityPredicateRow> predicates = CapabilityResultTestData.CreatePredicates(key);
        int selected = predicates.FindIndex(row => row.PredicateId == registration.PredicateId);
        predicates[selected] = new(key, registration.PredicateId, CapabilityAnswer.NotClaimed, null, MissingProof);
        DtypeCapabilityRow[] dtypes = UnknownDtypes(dtype, kind);
        CapabilityDeviceRow device = CapabilityResultTestData.CreateDeviceRow(key, dtypes);

        // When: Exact joins are validated and the unknown row is serialized.
        CapabilitiesResult result = new(
            ProtocolConstants.ContractId,
            [device],
            predicates,
            CapabilityResultTestData.Sha256,
            []
        );
        using JsonDocument json = JsonDocument.Parse(JsonSerializer.Serialize(result.PredicateRows[selected]));

        // Then: No fabricated evidence or false answer replaces the missing-proof disclosure.
        JsonElement row = json.RootElement;
        Assert.Equal("not_claimed", row.GetProperty("predicate_value").GetString());
        Assert.Equal(JsonValueKind.Null, row.GetProperty("evidence_reference").ValueKind);
        Assert.Equal(MissingProof, row.GetProperty("missing_proof").GetString());
        Assert.Equal(
            CapabilityAnswer.NotClaimed,
            result
                .DeviceRows[0]
                .DtypeCapabilities.Single(candidate => candidate.Dtype == dtype)
                .ValueForPredicateKind(kind)
        );
    }

    /// <summary>Proves missing-proof disclosures cannot be absent or blank.</summary>
    /// <param name="missingProof">One invalid disclosure.</param>
    [Theory]
    [InlineData(null, Label = "missing")]
    [InlineData("", Label = "empty")]
    [InlineData(" \t\n", Label = "whitespace")]
    public void ShouldRejectUnknownAnswerWhenMissingProofIsBlank(string? missingProof)
    {
        // Given: A dtype question whose missing observation is not named.
        CapabilityDeviceKey key = CapabilityResultTestData.CreateDeviceKey();
        string predicateId = DtypeRegistration("bf16", "type_present").PredicateId;

        // When: The unknown row is constructed.
        void Construct()
        {
            _ = new CapabilityPredicateRow(key, predicateId, CapabilityAnswer.NotClaimed, null, missingProof);
        }

        // Then: An unspecified absence never becomes an admitted capability answer.
        Assert.ThrowsAny<ArgumentException>(Construct);
    }

    /// <summary>Proves boolean proof and missing-proof disclosures are disjoint.</summary>
    /// <param name="mutation">One forbidden value/evidence combination.</param>
    [Theory]
    [InlineData("unknown-with-evidence", Label = "fabricated-pointer")]
    [InlineData("true-with-missing", Label = "positive-missing-proof")]
    [InlineData("false-with-missing", Label = "negative-missing-proof")]
    [InlineData("true-without-evidence", Label = "unproven-positive")]
    [InlineData("false-without-evidence", Label = "unproven-negative")]
    public void ShouldRejectPredicateWhenProofCombinationIsContradictory(string mutation)
    {
        // Given: One invalid combination at a registered dtype predicate.
        CapabilityDeviceKey key = CapabilityResultTestData.CreateDeviceKey();
        string predicateId = DtypeRegistration("bf16", "type_present").PredicateId;
        CapabilityAnswer answer =
            mutation == "unknown-with-evidence"
                ? CapabilityAnswer.NotClaimed
                : mutation.StartsWith("true", StringComparison.Ordinal);
        CapabilityEvidenceReference? evidence = mutation.EndsWith("without-evidence", StringComparison.Ordinal)
            ? null
            : CapabilityResultTestData.CreateRuntimeEvidence(key);
        string? missing = mutation.EndsWith("without-evidence", StringComparison.Ordinal) ? null : MissingProof;

        // When: Conditional predicate fields are validated.
        void Construct()
        {
            _ = new CapabilityPredicateRow(key, predicateId, answer, evidence, missing);
        }

        // Then: Every contradictory combination is rejected.
        Assert.Throws<ArgumentException>(Construct);
    }

    /// <summary>Proves non-dtype predicates retain boolean semantics.</summary>
    [Fact]
    public void ShouldRejectUnknownAnswerWhenPredicateIsProviderWide()
    {
        // Given: A strict-scalar predicate with a missing-proof answer.
        CapabilityDeviceKey key = CapabilityResultTestData.CreateDeviceKey();
        string predicateId = CapabilityRegistry.DotNetEducationalStrictScalarSemantics.PredicateId;

        // When: The provider-wide row is constructed.
        void Construct()
        {
            _ = new CapabilityPredicateRow(key, predicateId, CapabilityAnswer.NotClaimed, null, MissingProof);
        }

        // Then: The dtype-only extension does not weaken other predicates.
        Assert.Throws<ArgumentException>(Construct);
    }

    /// <summary>Proves a missing-proof presentation cannot join a boolean predicate.</summary>
    [Fact]
    public void ShouldRejectUnknownPresentationWhenPredicateStillClaimsBoolean()
    {
        // Given: A bf16 type answer changed to unknown while its predicate still proves true.
        DtypeCapabilityRow[] dtypes = UnknownDtypes("bf16", "type_present");

        // When: The exact dtype/predicate join is validated.
        void Construct()
        {
            _ = CapabilityResultTestData.CreateResult(dtypes);
        }

        // Then: Boolean and unknown answers are not treated as equivalent.
        ArgumentException error = Assert.Throws<ArgumentException>(Construct);
        Assert.Contains("dtype field", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Proves bool rows omit the missing-proof field entirely.</summary>
    [Fact]
    public void ShouldOmitMissingProofWhenBooleanPredicateHasResolvingEvidence()
    {
        // Given: Existing scoped positive and negative dtype evidence.
        CapabilityDeviceKey key = CapabilityResultTestData.CreateDeviceKey();
        List<CapabilityPredicateRow> predicates = CapabilityResultTestData.CreatePredicates(key);

        // When: All proven rows are serialized through the current model.
        using JsonDocument json = JsonDocument.Parse(JsonSerializer.Serialize(predicates));

        // Then: Both booleans retain proof without any missing_proof member.
        Assert.Contains(predicates, row => row.PredicateValue.IsTrue);
        Assert.Contains(predicates, row => row.PredicateValue.IsFalse);
        foreach (JsonElement row in json.RootElement.EnumerateArray())
        {
            Assert.True(row.GetProperty("predicate_value").ValueKind is JsonValueKind.True or JsonValueKind.False);
            Assert.Equal(JsonValueKind.Object, row.GetProperty("evidence_reference").ValueKind);
            Assert.False(row.TryGetProperty("missing_proof", out _));
        }
    }

    private static CapabilityPredicateRegistration DtypeRegistration(string dtype, string kind)
    {
        return CapabilityRegistry.PredicateRegistrations.Single(row =>
            row.Dtype == dtype
            && row.PredicateKind == kind
            && row.ProviderRouteId == CapabilityRegistry.DotNetEducationalStrictScalarSemantics.ProviderRouteId
        );
    }

    private static DtypeCapabilityRow[] UnknownDtypes(string dtype, string kind)
    {
        return
        [
            .. CapabilityResultTestData
                .CreateDtypes()
                .Select(row =>
                    row.Dtype != dtype
                        ? row
                        : new DtypeCapabilityRow(
                            row.Dtype,
                            kind == "type_present" ? CapabilityAnswer.NotClaimed : row.TypePresent,
                            kind == "library_accelerated" ? CapabilityAnswer.NotClaimed : row.LibraryAccelerated,
                            kind == "native_matrix_core_on_this_device"
                                ? CapabilityAnswer.NotClaimed
                                : row.NativeMatrixCoreOnThisDevice
                        )
                ),
        ];
    }
}
