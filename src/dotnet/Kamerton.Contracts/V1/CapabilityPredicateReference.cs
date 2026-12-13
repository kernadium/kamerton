using System.Text.Json.Serialization;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Contracts.V1;

/// <summary>Closed reference to one registered predicate evaluation.</summary>
public sealed record CapabilityPredicateReference
{
    /// <summary>Creates one predicate reference.</summary>
    public CapabilityPredicateReference(string predicateId, bool predicateValue)
    {
        PredicateId = CapabilityContractValidation.RequireIdentity(predicateId, nameof(predicateId));
        PredicateValue = predicateValue;
        _ = CapabilityRegistry.RequirePredicateRegistration(PredicateId);
    }

    /// <summary>Gets the shared predicate registration identity.</summary>
    [JsonPropertyName("predicate_id"), JsonPropertyOrder(0)]
    public string PredicateId { get; }

    /// <summary>Gets the exact evaluated predicate value.</summary>
    [JsonPropertyName("predicate_value"), JsonPropertyOrder(1)]
    public bool PredicateValue { get; }
}
