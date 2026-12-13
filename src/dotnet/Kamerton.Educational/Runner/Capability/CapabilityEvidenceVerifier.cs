using System;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Educational.Runner.Capability;

/// <summary>Reverifies retained capability bytes and every first-route evidence pointer.</summary>
internal static class CapabilityEvidenceVerifier
{
    internal static void Verify(
        ReadOnlySpan<byte> evidenceBytes,
        ArtifactReference artifact,
        CapabilitiesResult result,
        string producerIdentitySha256
    )
    {
        ArgumentNullException.ThrowIfNull(artifact);
        ArgumentNullException.ThrowIfNull(result);
        using JsonDocument document = CapabilityEvidenceEnvelope.ParseCanonical(evidenceBytes, artifact);
        CapabilityEvidenceEnvelope.Require(
            result.DeviceRows.Count == 1,
            "The scalar route must report exactly one device."
        );
        JsonElement evidence = document.RootElement;
        if (result.ResidentForwardSequence is not null)
        {
            CapabilityEvidenceEnvelope.Require(
                JsonElement.DeepEquals(
                    evidence.GetProperty("resident_forward_sequence"),
                    JsonSerializer.SerializeToElement(result.ResidentForwardSequence)
                ),
                "Resident forward advertisement differs from its executed probe."
            );
        }
        CapabilityDeviceRow device = result.DeviceRows[0];
        CapabilityEvidenceEnvelope.VerifyDeviceKeyFields(evidence.GetProperty("device_key"), device);
        CapabilityEvidenceEnvelope.Require(
            string.Equals(
                evidence.GetProperty("producer_identity_sha256").GetString(),
                producerIdentitySha256,
                StringComparison.Ordinal
            ),
            "Capability evidence producer identity does not match the executing build."
        );
        VerifyPredicates(evidence, artifact, result, producerIdentitySha256);
        VerifyTopology(evidence, artifact, device.Topology, producerIdentitySha256);
    }

    private static void VerifyPredicates(
        JsonElement evidence,
        ArtifactReference artifact,
        CapabilitiesResult result,
        string producerIdentitySha256
    )
    {
        string strictPredicateId = evidence.GetProperty("predicate_id").GetString()
            ?? throw Invalid("Strict capability predicate identity is absent.");
        Require(
            string.Equals(
                strictPredicateId,
                CapabilityRegistry.DotNetEducationalStrictScalarSemantics.PredicateId,
                StringComparison.Ordinal
            ),
            "Strict capability evidence names a foreign predicate identity."
        );
        string assessmentIdentity = evidence.GetProperty("assessment_identity").GetString()
            ?? throw Invalid("Strict capability assessment identity is absent.");
        foreach (CapabilityPredicateRow predicate in result.PredicateRows)
        {
            CapabilityPredicateRegistration registration = CapabilityEvidenceAddressing.Registration(
                predicate.PredicateId
            );
            if (predicate.PredicateValue.IsNotClaimed)
            {
                JsonElement unclaimed = CapabilityJsonPointer.Resolve(
                    evidence,
                    CapabilityEvidenceAddressing.ExpectedPointer(registration)
                );
                Require(
                    registration.Dtype is not null
                        && predicate.EvidenceReference is null
                        && !string.IsNullOrWhiteSpace(predicate.MissingProof)
                        && unclaimed.ValueKind == JsonValueKind.String
                        && unclaimed.GetString() == "not_claimed",
                    "Unclaimed educational capability does not join its missing proof and retained answer."
                );
                continue;
            }

            CapabilityEvidenceReference reference = predicate.EvidenceReference
                ?? throw Invalid("The observed .NET predicate must retain its actual proof.");
            VerifyReference(reference, artifact, producerIdentitySha256);
            Require(
                string.Equals(
                    reference.EvidenceJsonPointer,
                    CapabilityEvidenceAddressing.ExpectedPointer(registration),
                    StringComparison.Ordinal
                ),
                "Capability predicate evidence pointer does not bind its registered fact."
            );
            CapabilityEvidenceAddressing.VerifyContainingRowIdentity(evidence, registration);
            JsonElement resolved = CapabilityJsonPointer.Resolve(evidence, reference.EvidenceJsonPointer);
            Require(
                resolved.ValueKind is JsonValueKind.True or JsonValueKind.False,
                "Capability predicate evidence pointer does not resolve a boolean."
            );
            Require(
                resolved.GetBoolean() == predicate.PredicateValue,
                "Capability predicate evidence value does not match its row."
            );
            if (ReferenceEquals(registration, CapabilityRegistry.DotNetEducationalStrictScalarSemantics))
            {
                Require(
                    string.Equals(reference.QueryId, assessmentIdentity, StringComparison.Ordinal),
                    "Strict capability query identity does not match its assessment identity."
                );
            }
        }
    }

    private static void VerifyTopology(
        JsonElement evidence,
        ArtifactReference artifact,
        CapabilityTopology topology,
        string producerIdentitySha256
    )
    {
        CapabilityEvidenceReference?[] references =
        [
            topology.ComputeUnitCount.NonExposureEvidence,
            topology.CacheHierarchy.L1.Capacity.NonExposureEvidence,
            topology.CacheHierarchy.L1.LineSize.NonExposureEvidence,
            topology.CacheHierarchy.L2.Capacity.NonExposureEvidence,
            topology.CacheHierarchy.L2.LineSize.NonExposureEvidence,
            topology.CacheHierarchy.Llc.Capacity.NonExposureEvidence,
            topology.CacheHierarchy.Llc.LineSize.NonExposureEvidence,
        ];
        for (int index = 0; index < references.Length; index++)
        {
            VerifyNotExposed(evidence, artifact, references[index], producerIdentitySha256, index);
        }
    }

    private static void VerifyNotExposed(
        JsonElement evidence,
        ArtifactReference artifact,
        CapabilityEvidenceReference? reference,
        string producerIdentitySha256,
        int factIndex
    )
    {
        CapabilityEvidenceReference requiredReference = reference
            ?? throw Invalid("A topology non-exposure reference is absent.");
        VerifyReference(requiredReference, artifact, producerIdentitySha256);
        string expectedPointer = $"/topology_queries/{factIndex}/query_result";
        Require(
            string.Equals(requiredReference.EvidenceJsonPointer, expectedPointer, StringComparison.Ordinal),
            "A topology evidence pointer does not bind its registered fact."
        );
        JsonElement query = evidence.GetProperty("topology_queries")[factIndex];
        CapabilityEvidenceDtoAddressing.RequireField(
            query,
            "fact_id",
            CapabilityAssessment.NotExposedTopologyFactIds[factIndex]
        );
        CapabilityEvidenceDtoAddressing.RequireField(query, "reason_code", CapabilityAssessment.NotExposedReasonCode);
        JsonElement resolved = CapabilityJsonPointer.Resolve(evidence, requiredReference.EvidenceJsonPointer);
        Require(
            resolved.ValueKind == JsonValueKind.String
                && string.Equals(resolved.GetString(), "not_exposed", StringComparison.Ordinal),
            "A topology evidence pointer does not resolve its non-exposure result."
        );
    }

    private static void VerifyReference(
        CapabilityEvidenceReference reference,
        ArtifactReference artifact,
        string producerIdentitySha256
    )
    {
        Require(
            string.Equals(reference.EvidencePath, artifact.Path, StringComparison.Ordinal)
                && string.Equals(reference.EvidenceMediaType, artifact.MediaType, StringComparison.Ordinal)
                && string.Equals(reference.EvidenceByteCount, artifact.ByteCount, StringComparison.Ordinal)
                && string.Equals(reference.EvidenceSha256, artifact.Sha256, StringComparison.Ordinal),
            "Capability evidence reference does not authenticate the retained output."
        );
        Require(
            string.Equals(reference.ProducerIdentitySha256, producerIdentitySha256, StringComparison.Ordinal),
            "Capability evidence reference has a foreign producer identity."
        );
    }

    private static void Require(bool condition, string message)
    {
        CapabilityEvidenceEnvelope.Require(condition, message);
    }

    private static InvalidOperationException Invalid(string message)
    {
        return new InvalidOperationException(message);
    }
}
