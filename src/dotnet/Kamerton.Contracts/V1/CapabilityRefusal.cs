using System;
using System.Text.Json.Serialization;

namespace Kamerton.Contracts.V1;

/// <summary>Explains a valid request that the selected execution route cannot perform exactly.</summary>
public sealed record CapabilityRefusal
{
    /// <summary>Creates a refusal whose named capability predicate evaluated false.</summary>
    /// <param name="reasonCode">Stable capability-refusal reason.</param>
    /// <param name="explanation">Human-readable refusal explanation.</param>
    /// <param name="capabilityPredicateId">Exact predicate that was evaluated.</param>
    /// <param name="predicateValue">Predicate result, which must be false.</param>
    [JsonConstructor]
    public CapabilityRefusal(string reasonCode, string explanation, string capabilityPredicateId, bool predicateValue)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(reasonCode);
        ArgumentException.ThrowIfNullOrWhiteSpace(explanation);
        ArgumentException.ThrowIfNullOrWhiteSpace(capabilityPredicateId);
        if (predicateValue)
        {
            throw new ArgumentException("A capability-refusal predicate value must be false.");
        }

        CapabilityPredicateRegistration registration = CapabilityRegistry.RequirePredicateRegistration(
            capabilityPredicateId
        );
        if (!string.Equals(reasonCode, registration.UnsupportedReasonCode, StringComparison.Ordinal))
        {
            throw new ArgumentException(
                "A capability-refusal reason must equal the predicate registration's reason.",
                nameof(reasonCode)
            );
        }

        ReasonCode = reasonCode;
        Explanation = explanation;
        CapabilityPredicateId = capabilityPredicateId;
        PredicateValue = predicateValue;
    }

    /// <summary>Gets the stable capability-refusal reason.</summary>
    [JsonPropertyName("reason_code"), JsonPropertyOrder(0)]
    public string ReasonCode { get; }

    /// <summary>Gets the human-readable refusal explanation.</summary>
    [JsonPropertyName("explanation"), JsonPropertyOrder(1)]
    public string Explanation { get; }

    /// <summary>Gets the exact capability predicate that evaluated false.</summary>
    [JsonPropertyName("capability_predicate_id"), JsonPropertyOrder(2)]
    public string CapabilityPredicateId { get; }

    /// <summary>Gets the capability predicate result, which is always false.</summary>
    [JsonPropertyName("predicate_value"), JsonPropertyOrder(3)]
    public bool PredicateValue { get; }
}
