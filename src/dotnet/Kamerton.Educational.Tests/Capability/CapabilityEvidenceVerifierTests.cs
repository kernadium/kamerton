using System;
using System.Linq;
using System.Reflection;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Runner.Capability;
using Xunit;
using static Kamerton.Educational.Tests.Capability.CapabilityEvidenceVerifierFixture;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Verifies retained capability evidence remains semantically bound.</summary>
public sealed class CapabilityEvidenceVerifierTests
{
    /// <summary>Targets each missing-proof join after valid construction and artifact authentication.</summary>
    [Theory]
    [InlineData("boolean-answer", Label = "boolean-retained-answer")]
    [InlineData("foreign-answer", Label = "foreign-retained-answer")]
    [InlineData("unexpected-proof", Label = "unexpected-boolean-proof")]
    [InlineData("null-reason", Label = "null-missing-proof")]
    [InlineData("empty-reason", Label = "empty-missing-proof")]
    public void ShouldRejectUnclaimedJoinWhenItsRetainedAnswerOrMissingProofIsAltered(string mutation)
    {
        // Given: A valid engine-owned unknown matrix answer, independently verified first.
        CapabilityAssessment assessment = CreateAssessment();
        byte[] original = CapabilityEvidenceJson.Serialize(assessment, ProducerIdentitySha256);
        CapabilityEvidenceVerifier.Verify(
            original,
            CreateArtifact(original),
            ComposeResult(assessment, CreateArtifact(original)),
            ProducerIdentitySha256
        );
        byte[] bytes = original;
        switch (mutation)
        {
            case "boolean-answer":
                bytes = MutateEvidence(original, static evidence =>
                    evidence["dtype_predicates"]![0]!["native_matrix_core_on_this_device"] = JsonValue.Create(false)
                );
                break;
            case "foreign-answer":
                bytes = MutateEvidence(original, static evidence =>
                    evidence["dtype_predicates"]![0]!["native_matrix_core_on_this_device"] = JsonValue.Create(
                        "unavailable"
                    )
                );
                break;
        }
        ArtifactReference artifact = CreateArtifact(bytes);
        CapabilitiesResult result = ComposeResult(assessment, artifact);
        CapabilityPredicateRow unknown = result.PredicateRows.First(row => row.PredicateValue.IsNotClaimed);
        switch (mutation)
        {
            case "unexpected-proof":
                CapabilityEvidenceReference? booleanProof = result
                    .PredicateRows.First(row => !row.PredicateValue.IsNotClaimed)
                    .EvidenceReference;
                typeof(CapabilityPredicateRow)
                    .GetField("<EvidenceReference>k__BackingField", BindingFlags.Instance | BindingFlags.NonPublic)!
                    .SetValue(unknown, booleanProof);
                break;
            case "null-reason":
                typeof(CapabilityPredicateRow)
                    .GetField("<MissingProof>k__BackingField", BindingFlags.Instance | BindingFlags.NonPublic)!
                    .SetValue(unknown, null);
                break;
            case "empty-reason":
                typeof(CapabilityPredicateRow)
                    .GetField("<MissingProof>k__BackingField", BindingFlags.Instance | BindingFlags.NonPublic)!
                    .SetValue(unknown, string.Empty);
                break;
        }

        // When: The verifier reaches the mutated not_claimed join, not the DTO constructor.
        InvalidOperationException failure = Assert.Throws<InvalidOperationException>(() =>
            CapabilityEvidenceVerifier.Verify(bytes, artifact, result, ProducerIdentitySha256)
        );
        // Then: The new rejection branch itself fires with its precise message.
        Assert.Equal(
            "Unclaimed educational capability does not join its missing proof and retained answer.",
            failure.Message
        );
    }

    /// <summary>Proves adversarial DTO mutation cannot bypass the verifier's Boolean-proof guard.</summary>
    [Fact]
    public void ShouldRejectMissingProofWhenABooleanPredicateIsMutatedAfterConstruction()
    {
        // Given: Valid engine-owned evidence, then a planted null beyond the constructor guard.
        CapabilityAssessment assessment = CreateAssessment();
        byte[] bytes = CapabilityEvidenceJson.Serialize(assessment, ProducerIdentitySha256);
        ArtifactReference artifact = CreateArtifact(bytes);
        CapabilitiesResult result = ComposeResult(assessment, artifact);
        typeof(CapabilityPredicateRow)
            .GetField("<EvidenceReference>k__BackingField", BindingFlags.Instance | BindingFlags.NonPublic)!
            .SetValue(result.PredicateRows.First(row => !row.PredicateValue.IsNotClaimed), null);
        // When: The production verifier independently checks the already-constructed DTO.
        InvalidOperationException failure = Assert.Throws<InvalidOperationException>(() =>
            CapabilityEvidenceVerifier.Verify(bytes, artifact, result, ProducerIdentitySha256)
        );
        // Then: Missing Boolean evidence fires its exact guard, not some later validation branch.
        Assert.Equal("The observed .NET predicate must retain its actual proof.", failure.Message);
    }

    /// <summary>A reauthenticated negative probe cannot be advertised as implemented.</summary>
    [Fact]
    public void ShouldRejectResidentAdvertisementWhenTheExecutedEvidenceDisagrees()
    {
        // Given: Complete, authenticated evidence containing an explicit negative observation.
        CapabilityAssessment assessment = CreateAssessment();
        ExecutionConfiguration route = Kamerton.Educational.Runner.Executions.EducationalExecution.BFloat16Route;
        byte[] bytes = CapabilityEvidenceJson.Serialize(
            assessment,
            ProducerIdentitySha256,
            [new TrainingStateResidencyRow(route, TrainingStateResidencyRow.NotStarted)]
        );
        ArtifactReference artifact = CreateArtifact(bytes);
        CapabilitiesResult result = ComposeResult(assessment, artifact)
            .WithResidentForwardSequence([new TrainingStateResidencyRow(route, TrainingStateResidencyRow.Implemented)]);
        // When: The production verifier compares the advertised row with the retained executed result.
        InvalidOperationException failure = Assert.Throws<InvalidOperationException>(() =>
            CapabilityEvidenceVerifier.Verify(bytes, artifact, result, ProducerIdentitySha256)
        );
        // Then: Artifact authentication does not conceal the precise resident support mismatch.
        Assert.Equal("Resident forward advertisement differs from its executed probe.", failure.Message);
    }

    /// <summary>Verifies a re-authenticated predicate mutation cannot replace assessed truth.</summary>
    [Fact]
    public void ShouldRejectEvidenceWhenPredicatePointerResolvesAlteredValue()
    {
        // Given: Canonical capability evidence whose strict predicate value is altered
        CapabilityAssessment assessment = CreateAssessment();
        byte[] original = CapabilityEvidenceJson.Serialize(assessment, ProducerIdentitySha256);
        byte[] altered = MutateEvidence(original, static evidence =>
        {
            bool predicateValue = evidence["predicate_value"]!.GetValue<bool>();
            evidence["predicate_value"] = !predicateValue;
        });
        ArtifactReference artifact = CreateArtifact(altered);
        CapabilitiesResult result = ComposeResult(assessment, artifact);

        // When: The verifier resolves the unchanged predicate pointer against the altered value
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() =>
            CapabilityEvidenceVerifier.Verify(altered, artifact, result, ProducerIdentitySha256)
        );

        // Then: Correct artifact authentication cannot conceal the semantic mismatch
        Assert.Equal("Capability predicate evidence value does not match its row.", error.Message);
    }

    /// <summary>Verifies a re-authenticated topology mutation cannot claim non-exposure.</summary>
    [Fact]
    public void ShouldRejectEvidenceWhenTopologyNonExposureValueIsAltered()
    {
        // Given: Canonical capability evidence whose first topology result is altered
        CapabilityAssessment assessment = CreateAssessment();
        byte[] original = CapabilityEvidenceJson.Serialize(assessment, ProducerIdentitySha256);
        byte[] altered = MutateEvidence(original, static evidence =>
        {
            JsonArray queries = evidence["topology_queries"]!.AsArray();
            queries[0]!.AsObject()["query_result"] = "reported";
        });
        ArtifactReference artifact = CreateArtifact(altered);
        CapabilitiesResult result = ComposeResult(assessment, artifact);

        // When: The verifier resolves the topology pointer against the altered result
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() =>
            CapabilityEvidenceVerifier.Verify(altered, artifact, result, ProducerIdentitySha256)
        );

        // Then: Correct artifact authentication cannot conceal the non-exposure mismatch
        Assert.Equal("A topology evidence pointer does not resolve its non-exposure result.", error.Message);
    }

    /// <summary>Verifies equal booleans cannot make two predicate pointers interchangeable.</summary>
    [Fact]
    public void ShouldRejectEvidenceWhenFirstPredicatePointerTargetsSameValuedFact()
    {
        // Given: A valid dtype-presence runtime query pointed at the other true dtype query.
        CapabilityAssessment assessment = CreateAssessment();
        byte[] evidence = CapabilityEvidenceJson.Serialize(assessment, ProducerIdentitySha256);
        ArtifactReference artifact = CreateArtifact(evidence);
        CapabilitiesResult composed = ComposeResult(assessment, artifact);
        Assert.All(
            composed.PredicateRows.Where(row => row.PredicateId.EndsWith(".type_present", StringComparison.Ordinal)),
            row => Assert.True(row.PredicateValue.IsTrue)
        );
        CapabilitiesResult altered = SwapFirstPredicatePointer(composed);

        // When: The verifier checks the pointer against its predicate registration
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() =>
            CapabilityEvidenceVerifier.Verify(evidence, artifact, altered, ProducerIdentitySha256)
        );

        // Then: Same-valued evidence from a different fact is rejected
        Assert.Equal("Capability predicate evidence pointer does not bind its registered fact.", error.Message);
    }

    /// <summary>Verifies retained strict evidence cannot name another predicate.</summary>
    [Fact]
    public void ShouldRejectEvidenceWhenTopLevelPredicateIdentityIsForeign()
    {
        // Given: Re-authenticated evidence whose top-level predicate identity is foreign
        CapabilityAssessment assessment = CreateAssessment();
        byte[] original = CapabilityEvidenceJson.Serialize(assessment, ProducerIdentitySha256);
        byte[] altered = MutateEvidence(original, static evidence =>
        {
            evidence["predicate_id"] = "foreign.strict_scalar_semantics";
        });
        ArtifactReference artifact = CreateArtifact(altered);
        CapabilitiesResult result = ComposeResult(assessment, artifact);

        // When: The verifier binds the retained identity to the strict registration
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() =>
            CapabilityEvidenceVerifier.Verify(altered, artifact, result, ProducerIdentitySha256)
        );

        // Then: Correct artifact authentication cannot conceal the foreign identity
        Assert.Equal("Strict capability evidence names a foreign predicate identity.", error.Message);
    }

    /// <summary>Verifies topology values cannot be relabeled as another fact.</summary>
    [Fact]
    public void ShouldRejectEvidenceWhenTopologyFactIdentityIsAltered()
    {
        // Given: Re-authenticated topology evidence whose first fact identity is altered
        CapabilityAssessment assessment = CreateAssessment();
        byte[] original = CapabilityEvidenceJson.Serialize(assessment, ProducerIdentitySha256);
        byte[] altered = AlterFirstTopologyFactIdentity(original);
        ArtifactReference artifact = CreateArtifact(altered);
        CapabilitiesResult result = ComposeResult(assessment, artifact);

        // When: The verifier binds the first topology row to its registered fact
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() =>
            CapabilityEvidenceVerifier.Verify(altered, artifact, result, ProducerIdentitySha256)
        );

        // Then: The same non-exposure value cannot be relabeled as another fact
        Assert.Equal("Capability evidence field fact_id does not match its result row.", error.Message);
    }
}
