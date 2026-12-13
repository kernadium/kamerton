using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Educational.Runner.Capability;

/// <summary>Composes an assessed route with one retained evidence-artifact identity.</summary>
internal sealed class CapabilityResultComposer
{
    private readonly CapabilityAssessment assessment;
    private readonly CapabilityEvidenceArtifactBinding evidence;

    internal CapabilityResultComposer(
        CapabilityAssessment assessment,
        ArtifactReference artifact,
        IReadOnlyList<string> producerArgv,
        string producerIdentitySha256
    )
    {
        this.assessment = assessment ?? throw new ArgumentNullException(nameof(assessment));
        evidence = new CapabilityEvidenceArtifactBinding(artifact, producerArgv, producerIdentitySha256);
    }

    internal CapabilitiesResult Compose(
        string selftestFixtureRosterSha256,
        IReadOnlyList<TrainingStateResidencyRow> residency
    )
    {
        List<CapabilityPredicateRow> predicateRows = [];
        foreach (CapabilityPredicateRegistration registration in CapabilityRegistry.PredicateRegistrations)
        {
            if (!string.Equals(registration.ProviderRouteId, ProviderRouteId, StringComparison.Ordinal))
            {
                continue;
            }

            CapabilityAnswer value = assessment.PredicateValue(registration);
            predicateRows.Add(
                new CapabilityPredicateRow(
                    assessment.DeviceKey,
                    registration.PredicateId,
                    value,
                    value.IsNotClaimed ? null : CreatePredicateEvidence(registration, value.RequireBoolean()),
                    value.IsNotClaimed
                        ? registration.PredicateKind == "library_accelerated"
                            ? "dotnet_educational has no bound library-acceleration runtime query or dependency-closure proof."
                            : "dotnet_educational has no bound emitted-code matrix non-use proof."
                        : null
                )
            );
        }

        CapabilityDeviceRow deviceRow = new(assessment.DeviceKey, CreateTopology(), assessment.DtypeRows, []);
        return new CapabilitiesResult(
            ProtocolConstants.ContractId,
            [deviceRow],
            predicateRows,
            selftestFixtureRosterSha256,
            residency
        );
    }

    private string ProviderRouteId =>
        assessment.DeviceKey.EngineId + "." + assessment.DeviceKey.BackendId + "." + assessment.DeviceKey.ProviderId;

    private CapabilityTopology CreateTopology()
    {
        CapabilityFactSlot<string> computeUnitCount = CreateNotExposedSlot<string>(0);
        CapabilityFactSlot<string> waveWidth = CreateNotApplicableSlot<string>(
            CapabilityRegistry.DotNetEducationalVectorInstructionRoutePresent
        );
        CacheHierarchy caches = new(CreateCacheLevel(1), CreateCacheLevel(3), CreateCacheLevel(5));
        CapabilityFactSlot<string> sharedMemory = CreateNotApplicableSlot<string>(
            CapabilityRegistry.DotNetEducationalSoftwareManagedSharedMemoryRoutePresent
        );
        return new CapabilityTopology(computeUnitCount, waveWidth, caches, sharedMemory);
    }

    private CacheLevel CreateCacheLevel(int capacityFactIndex)
    {
        CapabilityFactSlot<CacheCapacity> capacity = CreateNotExposedSlot<CacheCapacity>(capacityFactIndex);
        CapabilityFactSlot<string> lineSize = CreateNotExposedSlot<string>(capacityFactIndex + 1);
        return new CacheLevel(capacity, lineSize);
    }

    private CapabilityFactSlot<TValue> CreateNotExposedSlot<TValue>(int factIndex)
        where TValue : class
    {
        string factId = CapabilityAssessment.NotExposedTopologyFactIds[factIndex];
        CapabilityEvidenceReference reference = evidence.RuntimeQuery(
            $"/topology_queries/{factIndex}/query_result",
            "dotnet_educational.runtime_query.topology." + factId,
            assessment.DeviceKey
        );
        return CapabilityFactSlot.NotExposed<TValue>(CapabilityAssessment.NotExposedReasonCode, reference);
    }

    private static CapabilityFactSlot<TValue> CreateNotApplicableSlot<TValue>(
        CapabilityPredicateRegistration registration
    )
        where TValue : class
    {
        CapabilityPredicateReference predicate = new(registration.PredicateId, false);
        return CapabilityFactSlot.NotApplicable<TValue>(registration.UnsupportedReasonCode, predicate);
    }

    private CapabilityEvidenceReference CreatePredicateEvidence(
        CapabilityPredicateRegistration registration,
        bool value
    )
    {
        string pointer = CapabilityEvidenceAddressing.ExpectedPointer(registration);
        if (string.Equals(registration.EvaluationClassification, "runtime_query", StringComparison.Ordinal))
        {
            string queryId = ReferenceEquals(registration, CapabilityRegistry.DotNetEducationalStrictScalarSemantics)
                ? assessment.StrictScalarCapability.AssessmentIdentity
                : "dotnet_educational.runtime_query." + registration.PredicateId;
            return evidence.RuntimeQuery(pointer, queryId, assessment.DeviceKey);
        }

        return string.Equals(registration.EvaluationClassification, "compile_target", StringComparison.Ordinal)
            ? evidence.CompileTarget(
                pointer,
                assessment.DeviceKey.TargetIdentity,
                new CapabilityPredicateReference(registration.PredicateId, value)
            )
            : throw new InvalidOperationException("Capability predicate has an unsupported evaluation classification.");
    }
}
