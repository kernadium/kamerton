using System;
using System.Collections.Generic;
using System.Globalization;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Optimized.Runner.Capability;

/// <summary>Composes dotnet_optimized's observed SIMD facts with retained evidence.</summary>
internal sealed class OptimizedCapabilityResultComposer
{
    private readonly OptimizedCapabilityAssessment assessment;
    private readonly CapabilityEvidenceArtifactBinding evidence;

    internal OptimizedCapabilityResultComposer(
        OptimizedCapabilityAssessment assessment,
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
        IReadOnlyList<TrainingStateResidencyRow> residency,
        IReadOnlyList<TrainingStateResidencyRow>? residentForwardSequence = null
    )
    {
        List<CapabilityPredicateRow> predicates = [];
        foreach (CapabilityPredicateRegistration registration in CapabilityRegistry.PredicateRegistrations)
        {
            if (!string.Equals(registration.ProviderRouteId, ProviderRouteId, StringComparison.Ordinal))
            {
                continue;
            }

            CapabilityAnswer value = assessment.PredicateValue(registration);
            predicates.Add(
                new CapabilityPredicateRow(
                    assessment.DeviceKey,
                    registration.PredicateId,
                    value,
                    value.IsNotClaimed ? null : CreatePredicateEvidence(registration, value.RequireBoolean()),
                    value.IsNotClaimed
                        ? registration.PredicateKind == "library_accelerated"
                            ? "dotnet_optimized has no bound BF16 library-acceleration runtime query or dependency-closure proof."
                            : "dotnet_optimized has no bound emitted-code matrix non-use proof."
                        : null
                )
            );
        }

        CapabilityDeviceRow device = new(assessment.DeviceKey, CreateTopology(), assessment.DtypeRows, []);
        CapabilitiesResult result = new(
            ProtocolConstants.ContractId,
            [device],
            predicates,
            selftestFixtureRosterSha256,
            residency
        );
        return residentForwardSequence is null ? result : result.WithResidentForwardSequence(residentForwardSequence);
    }

    private static string ProviderRouteId =>
        CapabilityRegistry.DotNetOptimizedVectorInstructionRoutePresent.ProviderRouteId;

    private CapabilityTopology CreateTopology()
    {
        CapabilityFactSlot<string> computeUnitCount = CreateNotExposedSlot<string>(0);
        CapabilityFactSlot<string> waveWidth = assessment.VectorInstructionRoutePresent
            ? CapabilityFactSlot.Reported(
                assessment.VectorLaneCount!.Value.ToString(CultureInfo.InvariantCulture),
                CreateRuntimeEvidence("/vector_route/lane_count", "dotnet_optimized.runtime_query.vector_lane_count")
            )
            : CreateNotApplicableSlot<string>(CapabilityRegistry.DotNetOptimizedVectorInstructionRoutePresent);
        CacheHierarchy caches = new(CreateCacheLevel(1), CreateCacheLevel(3), CreateCacheLevel(5));
        CapabilityFactSlot<string> sharedMemory = CreateNotApplicableSlot<string>(
            CapabilityRegistry.DotNetOptimizedSoftwareManagedSharedMemoryRoutePresent
        );
        return new CapabilityTopology(computeUnitCount, waveWidth, caches, sharedMemory);
    }

    private CacheLevel CreateCacheLevel(int capacityFactIndex)
    {
        return new CacheLevel(
            CreateNotExposedSlot<CacheCapacity>(capacityFactIndex),
            CreateNotExposedSlot<string>(capacityFactIndex + 1)
        );
    }

    private CapabilityFactSlot<TValue> CreateNotExposedSlot<TValue>(int factIndex)
        where TValue : class
    {
        string factId = OptimizedCapabilityAssessment.NotExposedTopologyFactIds[factIndex];
        return CapabilityFactSlot.NotExposed<TValue>(
            OptimizedCapabilityAssessment.NotExposedReasonCode,
            CreateRuntimeEvidence(
                $"/topology_queries/{factIndex}/query_result",
                "dotnet_optimized.runtime_query.topology." + factId
            )
        );
    }

    private static CapabilityFactSlot<TValue> CreateNotApplicableSlot<TValue>(
        CapabilityPredicateRegistration registration
    )
        where TValue : class
    {
        return CapabilityFactSlot.NotApplicable<TValue>(
            registration.UnsupportedReasonCode,
            new CapabilityPredicateReference(registration.PredicateId, false)
        );
    }

    private CapabilityEvidenceReference CreatePredicateEvidence(
        CapabilityPredicateRegistration registration,
        bool value
    )
    {
        string pointer = OptimizedCapabilityEvidenceAddressing.ExpectedPointer(registration);
        return string.Equals(registration.EvaluationClassification, "runtime_query", StringComparison.Ordinal)
                ? CreateRuntimeEvidence(pointer, "dotnet_optimized.runtime_query." + registration.PredicateId)
            : string.Equals(registration.EvaluationClassification, "compile_target", StringComparison.Ordinal)
                ? evidence.CompileTarget(
                    pointer,
                    assessment.DeviceKey.TargetIdentity,
                    new CapabilityPredicateReference(registration.PredicateId, value)
                )
            : throw new InvalidOperationException("Capability predicate has an unsupported evidence classification.");
    }

    private CapabilityEvidenceReference CreateRuntimeEvidence(string pointer, string queryId)
    {
        return evidence.RuntimeQuery(pointer, queryId, assessment.DeviceKey);
    }
}
