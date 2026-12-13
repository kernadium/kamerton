using System;
using System.Collections.Generic;
using System.Text.Json.Serialization;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Contracts.V1;

/// <summary>Closed reported, not-exposed, or not-applicable capability fact union.</summary>
/// <typeparam name="TValue">The exact reported value type.</typeparam>
public sealed class CapabilityFactSlot<TValue>
    where TValue : class
{
    internal CapabilityFactSlot(
        string slotState,
        TValue? value,
        CapabilityEvidenceReference? provenance,
        string? reasonCode,
        CapabilityPredicateReference? routePredicate,
        CapabilityEvidenceReference? nonExposureEvidence
    )
    {
        SlotState = slotState;
        Value = CaptureValue(value);
        Provenance = provenance;
        ReasonCode = reasonCode;
        RoutePredicate = routePredicate;
        NonExposureEvidence = nonExposureEvidence;
    }

    /// <summary>Gets the selected fact-slot state.</summary>
    [JsonPropertyName("slot_state"), JsonPropertyOrder(0)]
    public string SlotState { get; }

    /// <summary>Gets the reported canonical value when present.</summary>
    [JsonPropertyName("value"), JsonPropertyOrder(1)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public TValue? Value { get; }

    /// <summary>Gets the evidence resolving a reported value.</summary>
    [JsonPropertyName("provenance"), JsonPropertyOrder(2)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public CapabilityEvidenceReference? Provenance { get; }

    /// <summary>Gets the stable reason for a missing or inapplicable value.</summary>
    [JsonPropertyName("reason_code"), JsonPropertyOrder(3)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public string? ReasonCode { get; }

    /// <summary>Gets the registered false route predicate for an inapplicable value.</summary>
    [JsonPropertyName("route_predicate"), JsonPropertyOrder(4)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public CapabilityPredicateReference? RoutePredicate { get; }

    /// <summary>Gets the evidence resolving a non-exposure result.</summary>
    [JsonPropertyName("non_exposure_evidence"), JsonPropertyOrder(5)]
    [JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)]
    public CapabilityEvidenceReference? NonExposureEvidence { get; }

    private static TValue? CaptureValue(TValue? value)
    {
        if (value is IReadOnlyList<NativeMatrixTileShape> tileShapes)
        {
            IReadOnlyList<NativeMatrixTileShape> captured = CapabilityContractValidation.Capture(tileShapes);
            return (TValue)(object)captured;
        }

        return value;
    }
}

/// <summary>Creates closed variants of strongly typed capability fact slots.</summary>
public static class CapabilityFactSlot
{
    /// <summary>Creates a reported fact with one resolving evidence reference.</summary>
    public static CapabilityFactSlot<TValue> Reported<TValue>(TValue value, CapabilityEvidenceReference provenance)
        where TValue : class
    {
        ArgumentNullException.ThrowIfNull(value);
        ArgumentNullException.ThrowIfNull(provenance);
        return new CapabilityFactSlot<TValue>("reported", value, provenance, null, null, null);
    }

    /// <summary>Creates a fact whose attempted query proved the value was not exposed.</summary>
    public static CapabilityFactSlot<TValue> NotExposed<TValue>(
        string reasonCode,
        CapabilityEvidenceReference nonExposureEvidence
    )
        where TValue : class
    {
        ArgumentNullException.ThrowIfNull(nonExposureEvidence);
        return new CapabilityFactSlot<TValue>(
            "not_exposed",
            null,
            null,
            CapabilityContractValidation.RequireIdentity(reasonCode, nameof(reasonCode)),
            null,
            nonExposureEvidence
        );
    }

    /// <summary>Creates a fact excluded by one registered false route predicate.</summary>
    public static CapabilityFactSlot<TValue> NotApplicable<TValue>(
        string reasonCode,
        CapabilityPredicateReference routePredicate
    )
        where TValue : class
    {
        ArgumentNullException.ThrowIfNull(routePredicate);
        CapabilityPredicateRegistration registration = CapabilityRegistry.RequirePredicateRegistration(
            routePredicate.PredicateId
        );
        return routePredicate.PredicateValue
            ? throw new ArgumentException(
                "A not-applicable route predicate must evaluate false.",
                nameof(routePredicate)
            )
            : CreateNotApplicable<TValue>(reasonCode, routePredicate, registration);
    }

    private static CapabilityFactSlot<TValue> CreateNotApplicable<TValue>(
        string reasonCode,
        CapabilityPredicateReference routePredicate,
        CapabilityPredicateRegistration registration
    )
        where TValue : class
    {
        return string.Equals(reasonCode, registration.UnsupportedReasonCode, StringComparison.Ordinal)
            ? new CapabilityFactSlot<TValue>("not_applicable", null, null, reasonCode, routePredicate, null)
            : throw new ArgumentException(
                "A not-applicable reason must equal the registration-owned false reason.",
                nameof(reasonCode)
            );
    }
}
