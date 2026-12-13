using System;
using System.Text.Json.Serialization;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Contracts.V1;

/// <summary>One evidenced registered predicate value for an exact device route.</summary>
public sealed class CapabilityPredicateRow : CapabilityDeviceKeyRow
{
    /// <summary>Creates one complete predicate row.</summary>
    public CapabilityPredicateRow(
        CapabilityDeviceKey deviceKey,
        string predicateId,
        CapabilityAnswer predicateValue,
        CapabilityEvidenceReference? evidenceReference,
        string? missingProof = null
    )
        : base(deviceKey)
    {
        PredicateId = CapabilityContractValidation.RequireIdentity(predicateId, nameof(predicateId));
        PredicateValue = predicateValue;
        CapabilityPredicateRegistration registration = CapabilityRegistry.RequirePredicateRegistration(PredicateId);
        if (predicateValue.IsNotClaimed)
        {
            if (registration.Dtype is null || evidenceReference is not null)
            {
                throw new ArgumentException("Only a dtype predicate may be not_claimed, with null evidence_reference.");
            }
            ArgumentException.ThrowIfNullOrWhiteSpace(missingProof);
        }
        else if (evidenceReference is null || missingProof is not null)
        {
            throw new ArgumentException("Boolean predicates require evidence_reference and forbid missing_proof.");
        }
        EvidenceReference = evidenceReference;
        MissingProof = missingProof;
    }

    /// <summary>Gets the shared predicate registration identity.</summary>
    [JsonPropertyName("predicate_id"), JsonPropertyOrder(5)]
    public string PredicateId { get; }

    /// <summary>Gets the exact evaluated predicate value.</summary>
    [JsonPropertyName("predicate_value"), JsonPropertyOrder(6)]
    public CapabilityAnswer PredicateValue { get; }

    /// <summary>Gets the closed evidence reference resolving this exact value.</summary>
    [JsonPropertyName("evidence_reference"), JsonPropertyOrder(7)]
    public CapabilityEvidenceReference? EvidenceReference { get; }

    /// <summary>Gets the actual missing observation, present only for a not_claimed dtype predicate.</summary>
    [JsonPropertyName("missing_proof"), JsonPropertyOrder(8)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? MissingProof { get; }
}
