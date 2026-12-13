using System;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Educational.Runner.Capability;

/// <summary>Resolves each registered capability fact to its exact retained JSON address.</summary>
internal static class CapabilityEvidenceAddressing
{
    internal static CapabilityPredicateRegistration Registration(string predicateId)
    {
        return CapabilityEvidenceDtoAddressing.Registration(predicateId);
    }

    internal static string ExpectedPointer(CapabilityPredicateRegistration registration)
    {
        return ReferenceEquals(registration, CapabilityRegistry.DotNetEducationalStrictScalarSemantics)
                ? "/predicate_value"
            : registration.Dtype is not null
                ? CapabilityEvidenceDtoAddressing.DtypePredicatePointer(registration.Dtype, registration.PredicateKind)
            : $"/provider_predicates/{ProviderIndex(registration)}/predicate_value";
    }

    internal static void VerifyContainingRowIdentity(JsonElement evidence, CapabilityPredicateRegistration registration)
    {
        if (ReferenceEquals(registration, CapabilityRegistry.DotNetEducationalStrictScalarSemantics))
        {
            return;
        }

        if (registration.Dtype is not null)
        {
            JsonElement dtypeRow = evidence.GetProperty("dtype_predicates")[
                CapabilityEvidenceDtoAddressing.DtypeIndex(registration.Dtype)
            ];
            CapabilityEvidenceDtoAddressing.RequireField(dtypeRow, "dtype", registration.Dtype);
            return;
        }

        JsonElement providerRow = evidence.GetProperty("provider_predicates")[ProviderIndex(registration)];
        CapabilityEvidenceDtoAddressing.RequireField(providerRow, "predicate_id", registration.PredicateId);
    }

    private static int ProviderIndex(CapabilityPredicateRegistration registration)
    {
        return ReferenceEquals(
                registration,
                CapabilityRegistry.DotNetEducationalSoftwareManagedSharedMemoryRoutePresent
            )
                ? 0
            : ReferenceEquals(registration, CapabilityRegistry.DotNetEducationalVectorInstructionRoutePresent) ? 1
            : throw new InvalidOperationException("Capability predicate is outside the evidence denominator.");
    }
}
