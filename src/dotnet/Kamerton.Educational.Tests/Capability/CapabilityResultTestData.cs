using System.Collections.Generic;
using Kamerton.Contracts.V1;

namespace Kamerton.Educational.Tests.Capability;

internal static class CapabilityResultTestData
{
    internal const string Sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    private static readonly string[] ProducerArguments = ["capability-probe"];

    internal static CapabilityDeviceKey CreateDeviceKey(string deviceId = "host_cpu")
    {
        return new CapabilityDeviceKey(
            "dotnet_educational",
            "cpu_scalar",
            "project_owned_scalar",
            deviceId,
            TargetIdentity.ObserveCurrentRuntime()
        );
    }

    internal static ArtifactReference CreateEvidenceArtifact()
    {
        return new ArtifactReference(
            "capability_evidence",
            ProtocolConstants.ContractId,
            "application/json",
            "evidence/capabilities.json",
            "1",
            Sha256
        );
    }

    internal static CapabilitiesResult CreateResult(
        IReadOnlyList<DtypeCapabilityRow>? dtypes = null,
        IReadOnlyList<InstructionRoute>? routes = null,
        string? nativeMatrixPredicateDtype = null,
        string? mismatchedEvidencePredicateId = null
    )
    {
        CapabilityDeviceKey key = CreateDeviceKey();
        CapabilityDeviceRow device = CreateDeviceRow(key, dtypes, routes);
        List<CapabilityPredicateRow> predicates = CreatePredicates(
            key,
            nativeMatrixPredicateDtype,
            mismatchedEvidencePredicateId
        );
        return new CapabilitiesResult(ProtocolConstants.ContractId, [device], predicates, Sha256, []);
    }

    internal static CapabilityDeviceRow CreateDeviceRow(
        CapabilityDeviceKey key,
        IReadOnlyList<DtypeCapabilityRow>? dtypes = null,
        IReadOnlyList<InstructionRoute>? routes = null
    )
    {
        CapabilityEvidenceReference observation = CreateRuntimeEvidence(key);
        return new CapabilityDeviceRow(key, CreateTopology(observation), dtypes ?? CreateDtypes(), routes ?? []);
    }

    internal static IReadOnlyList<DtypeCapabilityRow> CreateDtypes(bool nativeMatrixCore = false)
    {
        return
        [
            new DtypeCapabilityRow("bf16", true, false, nativeMatrixCore),
            new DtypeCapabilityRow("fp32", true, false, false),
        ];
    }

    internal static CapabilityTopology CreateTopology(CapabilityEvidenceReference observation)
    {
        CapabilityPredicateRegistration vector = CapabilityRegistry.DotNetEducationalVectorInstructionRoutePresent;
        CapabilityPredicateRegistration shared =
            CapabilityRegistry.DotNetEducationalSoftwareManagedSharedMemoryRoutePresent;
        return new CapabilityTopology(
            CapabilityFactSlot.NotExposed<string>("runtime_did_not_expose", observation),
            CapabilityFactSlot.NotApplicable<string>(
                vector.UnsupportedReasonCode,
                new CapabilityPredicateReference(vector.PredicateId, false)
            ),
            new CacheHierarchy(
                CreateCacheLevel(observation),
                CreateCacheLevel(observation),
                CreateCacheLevel(observation)
            ),
            CapabilityFactSlot.NotApplicable<string>(
                shared.UnsupportedReasonCode,
                new CapabilityPredicateReference(shared.PredicateId, false)
            )
        );
    }

    internal static CapabilityEvidenceReference CreateRuntimeEvidence(CapabilityDeviceKey key)
    {
        return CapabilityEvidenceReference.RuntimeQuery(
            "evidence/capabilities.json",
            "application/json",
            "1",
            Sha256,
            "/predicate_value",
            ProducerArguments,
            Sha256,
            Sha256,
            key
        );
    }

    internal static List<CapabilityPredicateRow> CreatePredicates(
        CapabilityDeviceKey key,
        string? nativeMatrixPredicateDtype = null,
        string? mismatchedEvidencePredicateId = null
    )
    {
        List<CapabilityPredicateRow> rows = [];
        foreach (CapabilityPredicateRegistration registration in CapabilityRegistry.PredicateRegistrations)
        {
            if (
                registration.ProviderRouteId
                != CapabilityRegistry.DotNetEducationalStrictScalarSemantics.ProviderRouteId
            )
            {
                continue;
            }

            bool value = PredicateValue(registration, nativeMatrixPredicateDtype);
            CapabilityDeviceKey evidenceKey =
                registration.PredicateId == mismatchedEvidencePredicateId ? CreateDeviceKey("other_cpu") : key;
            CapabilityEvidenceReference evidence =
                registration.EvaluationClassification == "compile_target"
                    ? CreateCompileEvidence(key, registration, value)
                    : CreateRuntimeEvidence(evidenceKey);
            rows.Add(new CapabilityPredicateRow(key, registration.PredicateId, value, evidence));
        }

        return rows;
    }

    private static CacheLevel CreateCacheLevel(CapabilityEvidenceReference observation)
    {
        return new CacheLevel(
            CapabilityFactSlot.NotExposed<CacheCapacity>("runtime_did_not_expose", observation),
            CapabilityFactSlot.NotExposed<string>("runtime_did_not_expose", observation)
        );
    }

    private static CapabilityEvidenceReference CreateCompileEvidence(
        CapabilityDeviceKey key,
        CapabilityPredicateRegistration registration,
        bool value
    )
    {
        return CapabilityEvidenceReference.CompileTarget(
            "evidence/capabilities.json",
            "application/json",
            "1",
            Sha256,
            "/predicate_value",
            ProducerArguments,
            Sha256,
            key.TargetIdentity,
            new CapabilityPredicateReference(registration.PredicateId, value)
        );
    }

    private static bool PredicateValue(CapabilityPredicateRegistration registration, string? nativeMatrixPredicateDtype)
    {
        return registration.PredicateKind == "type_present"
            || (
                registration.PredicateKind == "native_matrix_core_on_this_device"
                && registration.Dtype == nativeMatrixPredicateDtype
            )
            || ReferenceEquals(registration, CapabilityRegistry.DotNetEducationalStrictScalarSemantics);
    }
}
