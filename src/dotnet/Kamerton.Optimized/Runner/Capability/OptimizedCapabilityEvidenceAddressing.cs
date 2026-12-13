using System;
using System.Collections.Generic;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Optimized.Runner.Capability;

/// <summary>Resolves dotnet_optimized capability facts to their retained JSON addresses.</summary>
internal static class OptimizedCapabilityEvidenceAddressing
{
    internal static CapabilityPredicateRegistration Registration(string predicateId)
    {
        return CapabilityEvidenceDtoAddressing.Registration(predicateId);
    }

    internal static string ExpectedPointer(CapabilityPredicateRegistration registration)
    {
        if (registration.Dtype is not null)
        {
            return CapabilityEvidenceDtoAddressing.DtypePredicatePointer(
                registration.Dtype,
                registration.PredicateKind
            );
        }

        int index = ProviderIndex(registration);
        return $"/provider_predicates/{index}/predicate_value";
    }

    internal static void VerifyContainingRowIdentity(JsonElement evidence, CapabilityPredicateRegistration registration)
    {
        if (registration.Dtype is not null)
        {
            CapabilityEvidenceDtoAddressing.RequireField(
                evidence.GetProperty("dtype_predicates")[
                    CapabilityEvidenceDtoAddressing.DtypeIndex(registration.Dtype)
                ],
                "dtype",
                registration.Dtype
            );
            return;
        }

        JsonElement row = evidence.GetProperty("provider_predicates")[ProviderIndex(registration)];
        CapabilityEvidenceDtoAddressing.RequireField(row, "predicate_id", registration.PredicateId);
    }

    private static int ProviderIndex(CapabilityPredicateRegistration registration)
    {
        return registration.PredicateKind switch
        {
            "execution_environment_strict_scalar_semantics" => 0,
            "software_managed_shared_memory_route_present" => 1,
            "vector_instruction_route_present" => 2,
            _ => throw Invalid("Capability predicate is outside the dotnet_optimized denominator."),
        };
    }

    internal static void VerifyReference(
        CapabilityEvidenceReference reference,
        ArtifactReference artifact,
        IReadOnlyList<string> producerArgv,
        string producerIdentitySha256
    )
    {
        bool artifactMatches =
            string.Equals(reference.EvidencePath, artifact.Path, StringComparison.Ordinal)
            && string.Equals(reference.EvidenceMediaType, artifact.MediaType, StringComparison.Ordinal)
            && string.Equals(reference.EvidenceByteCount, artifact.ByteCount, StringComparison.Ordinal)
            && string.Equals(reference.EvidenceSha256, artifact.Sha256, StringComparison.Ordinal);
        if (!artifactMatches)
        {
            throw Invalid("Capability evidence reference does not authenticate the retained output.");
        }

        if (
            reference.ProducerExitCode != ProtocolConstants.SuccessExitCode
            || !string.Equals(reference.ProducerIdentitySha256, producerIdentitySha256, StringComparison.Ordinal)
            || !ArgvMatches(reference.ProducerArgv, producerArgv)
        )
        {
            throw Invalid("Capability evidence reference has a foreign producer identity.");
        }
    }

    internal static void VerifyPredicateProvenance(
        CapabilityEvidenceReference reference,
        CapabilityPredicateRegistration registration,
        CapabilityPredicateRow predicate,
        OptimizedCapabilityAssessment assessment
    )
    {
        if (string.Equals(registration.EvaluationClassification, "runtime_query", StringComparison.Ordinal))
        {
            VerifyRuntimeProvenance(
                reference,
                assessment.DeviceKey,
                "dotnet_optimized.runtime_query." + registration.PredicateId
            );
            return;
        }

        CapabilityPredicateReference? evaluated = reference.CapabilityPredicate;
        bool valid =
            string.Equals(registration.EvaluationClassification, "compile_target", StringComparison.Ordinal)
            && string.Equals(reference.ProvenanceClass, "compile_target", StringComparison.Ordinal)
            && reference.TargetIdentity == assessment.DeviceKey.TargetIdentity
            && evaluated is not null
            && string.Equals(evaluated.PredicateId, predicate.PredicateId, StringComparison.Ordinal)
            && evaluated.PredicateValue == predicate.PredicateValue;
        if (!valid)
        {
            throw Invalid("Compile-target evidence does not bind the exact evaluated predicate.");
        }
    }

    internal static void VerifyRuntimeProvenance(
        CapabilityEvidenceReference reference,
        CapabilityDeviceKey deviceKey,
        string queryId
    )
    {
        if (
            !string.Equals(reference.ProvenanceClass, "runtime_query", StringComparison.Ordinal)
            || reference.ExecutedDeviceIdentity != deviceKey
            || !string.Equals(reference.QueryId, queryId, StringComparison.Ordinal)
        )
        {
            throw Invalid("Runtime-query evidence does not bind the exact query and device.");
        }
    }

    private static bool ArgvMatches(IReadOnlyList<string> actual, IReadOnlyList<string> expected)
    {
        if (actual.Count != expected.Count)
        {
            return false;
        }

        for (int index = 0; index < actual.Count; index++)
        {
            if (!string.Equals(actual[index], expected[index], StringComparison.Ordinal))
            {
                return false;
            }
        }

        return true;
    }

    private static InvalidOperationException Invalid(string message)
    {
        return new InvalidOperationException(message);
    }
}
