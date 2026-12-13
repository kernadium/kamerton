using System;
using System.Text.Json;

namespace Kamerton.Contracts.V1.Capability;

/// <summary>Pure DTO lookup, dtype pointer addressing, and field-match checks for capability evidence JSON.</summary>
internal static class CapabilityEvidenceDtoAddressing
{
    internal static CapabilityPredicateRegistration Registration(string predicateId)
    {
        foreach (CapabilityPredicateRegistration registration in CapabilityRegistry.PredicateRegistrations)
        {
            if (string.Equals(registration.PredicateId, predicateId, StringComparison.Ordinal))
            {
                return registration;
            }
        }

        throw new InvalidOperationException("Capability result contains an unregistered predicate identity.");
    }

    internal static int DtypeIndex(string dtype)
    {
        return dtype switch
        {
            "bf16" => 0,
            "fp32" => 1,
            _ => throw new InvalidOperationException("Capability predicate dtype is outside the denominator."),
        };
    }

    internal static string DtypePredicateName(string predicateKind)
    {
        return predicateKind switch
        {
            "type_present" => "type_present",
            "library_accelerated" => "library_accelerated",
            "native_matrix_core_on_this_device" => "native_matrix_core_on_this_device",
            _ => throw new InvalidOperationException("Capability predicate kind is outside the evidence denominator."),
        };
    }

    internal static string DtypePredicatePointer(string dtype, string predicateKind)
    {
        return $"/dtype_predicates/{DtypeIndex(dtype)}/{DtypePredicateName(predicateKind)}";
    }

    internal static void RequireField(JsonElement owner, string name, string expected)
    {
        if (!string.Equals(owner.GetProperty(name).GetString(), expected, StringComparison.Ordinal))
        {
            throw new InvalidOperationException($"Capability evidence field {name} does not match its result row.");
        }
    }
}
