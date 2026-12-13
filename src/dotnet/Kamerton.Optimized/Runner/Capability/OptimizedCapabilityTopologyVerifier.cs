using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;

namespace Kamerton.Optimized.Runner.Capability;

/// <summary>Reauthenticates dotnet_optimized topology slots and instruction-route claims.</summary>
internal static class OptimizedCapabilityTopologyVerifier
{
    internal static void Verify(
        JsonElement evidence,
        ArtifactReference artifact,
        CapabilityDeviceRow device,
        OptimizedCapabilityAssessment assessment,
        IReadOnlyList<string> producerArgv,
        string producerIdentitySha256
    )
    {
        CapabilityTopology topology = device.Topology;
        VerifyNotExposedSlot(
            topology.ComputeUnitCount,
            evidence,
            artifact,
            assessment,
            producerArgv,
            producerIdentitySha256,
            0
        );
        VerifyCacheLevel(
            topology.CacheHierarchy.L1,
            evidence,
            artifact,
            assessment,
            producerArgv,
            producerIdentitySha256,
            1
        );
        VerifyCacheLevel(
            topology.CacheHierarchy.L2,
            evidence,
            artifact,
            assessment,
            producerArgv,
            producerIdentitySha256,
            3
        );
        VerifyCacheLevel(
            topology.CacheHierarchy.Llc,
            evidence,
            artifact,
            assessment,
            producerArgv,
            producerIdentitySha256,
            5
        );
        VerifyWaveWidth(topology.WaveWidth, evidence, artifact, assessment, producerArgv, producerIdentitySha256);
        VerifyNotApplicable(
            topology.SharedMemorySize,
            CapabilityRegistry.DotNetOptimizedSoftwareManagedSharedMemoryRoutePresent
        );
        OptimizedCapabilityInstructionRouteVerifier.Verify(device, evidence, assessment);
    }

    internal static void VerifyObservedWaveWidth(
        CapabilityFactSlot<string> waveWidth,
        OptimizedCapabilityAssessment assessment
    )
    {
        if (!assessment.VectorInstructionRoutePresent)
        {
            VerifyNotApplicable(waveWidth, CapabilityRegistry.DotNetOptimizedVectorInstructionRoutePresent);
            return;
        }

        string expected = assessment.VectorLaneCount!.Value.ToString(CultureInfo.InvariantCulture);
        bool valid =
            string.Equals(waveWidth.SlotState, "reported", StringComparison.Ordinal)
            && string.Equals(waveWidth.Value, expected, StringComparison.Ordinal)
            && waveWidth.Provenance is not null
            && waveWidth.ReasonCode is null
            && waveWidth.RoutePredicate is null
            && waveWidth.NonExposureEvidence is null;
        Require(valid, "Reported SIMD wave width differs from the observed lane count.");
    }

    internal static void VerifyNotApplicable<TValue>(
        CapabilityFactSlot<TValue> slot,
        CapabilityPredicateRegistration registration
    )
        where TValue : class
    {
        CapabilityPredicateReference? predicate = slot.RoutePredicate;
        bool valid =
            string.Equals(slot.SlotState, "not_applicable", StringComparison.Ordinal)
            && slot.Value is null
            && slot.Provenance is null
            && string.Equals(slot.ReasonCode, registration.UnsupportedReasonCode, StringComparison.Ordinal)
            && predicate is not null
            && string.Equals(predicate.PredicateId, registration.PredicateId, StringComparison.Ordinal)
            && !predicate.PredicateValue
            && slot.NonExposureEvidence is null;
        Require(valid, "Not-applicable fact does not bind its exact false route predicate.");
    }

    private static void VerifyWaveWidth(
        CapabilityFactSlot<string> waveWidth,
        JsonElement evidence,
        ArtifactReference artifact,
        OptimizedCapabilityAssessment assessment,
        IReadOnlyList<string> producerArgv,
        string producerIdentitySha256
    )
    {
        VerifyObservedWaveWidth(waveWidth, assessment);
        if (!assessment.VectorInstructionRoutePresent)
        {
            return;
        }

        CapabilityEvidenceReference reference = waveWidth.Provenance!;
        OptimizedCapabilityEvidenceAddressing.VerifyReference(
            reference,
            artifact,
            producerArgv,
            producerIdentitySha256
        );
        OptimizedCapabilityEvidenceAddressing.VerifyRuntimeProvenance(
            reference,
            assessment.DeviceKey,
            "dotnet_optimized.runtime_query.vector_lane_count"
        );
        Require(
            string.Equals(reference.EvidenceJsonPointer, "/vector_route/lane_count", StringComparison.Ordinal),
            "SIMD wave-width evidence points outside the observed lane count."
        );
        JsonElement laneCount = CapabilityJsonPointer.Resolve(evidence, reference.EvidenceJsonPointer);
        Require(
            laneCount.ValueKind == JsonValueKind.String
                && string.Equals(laneCount.GetString(), waveWidth.Value, StringComparison.Ordinal),
            "SIMD wave-width evidence does not match the observed result value."
        );
    }

    private static void VerifyCacheLevel(
        CacheLevel level,
        JsonElement evidence,
        ArtifactReference artifact,
        OptimizedCapabilityAssessment assessment,
        IReadOnlyList<string> producerArgv,
        string producerIdentitySha256,
        int firstFactIndex
    )
    {
        VerifyNotExposedSlot(
            level.Capacity,
            evidence,
            artifact,
            assessment,
            producerArgv,
            producerIdentitySha256,
            firstFactIndex
        );
        VerifyNotExposedSlot(
            level.LineSize,
            evidence,
            artifact,
            assessment,
            producerArgv,
            producerIdentitySha256,
            firstFactIndex + 1
        );
    }

    private static void VerifyNotExposedSlot<TValue>(
        CapabilityFactSlot<TValue> slot,
        JsonElement evidence,
        ArtifactReference artifact,
        OptimizedCapabilityAssessment assessment,
        IReadOnlyList<string> producerArgv,
        string producerIdentitySha256,
        int factIndex
    )
        where TValue : class
    {
        CapabilityEvidenceReference reference = slot.NonExposureEvidence
            ?? throw Invalid("A topology non-exposure reference is absent.");
        bool valid =
            string.Equals(slot.SlotState, "not_exposed", StringComparison.Ordinal)
            && slot.Value is null
            && slot.Provenance is null
            && string.Equals(
                slot.ReasonCode,
                OptimizedCapabilityAssessment.NotExposedReasonCode,
                StringComparison.Ordinal
            )
            && slot.RoutePredicate is null;
        Require(valid, "Topology non-exposure slot has an invalid state or reason.");
        OptimizedCapabilityEvidenceAddressing.VerifyReference(
            reference,
            artifact,
            producerArgv,
            producerIdentitySha256
        );
        string factId = OptimizedCapabilityAssessment.NotExposedTopologyFactIds[factIndex];
        OptimizedCapabilityEvidenceAddressing.VerifyRuntimeProvenance(
            reference,
            assessment.DeviceKey,
            "dotnet_optimized.runtime_query.topology." + factId
        );
        string expectedPointer = $"/topology_queries/{factIndex}/query_result";
        Require(
            string.Equals(reference.EvidenceJsonPointer, expectedPointer, StringComparison.Ordinal),
            "A topology evidence pointer does not bind its registered fact."
        );
        JsonElement query = evidence.GetProperty("topology_queries")[factIndex];
        RequireField(query, "fact_id", factId);
        RequireField(query, "reason_code", OptimizedCapabilityAssessment.NotExposedReasonCode);
        RequireField(query, "query_result", "not_exposed");
    }

    private static void RequireField(JsonElement owner, string name, string expected)
    {
        Require(
            string.Equals(owner.GetProperty(name).GetString(), expected, StringComparison.Ordinal),
            $"Capability evidence field {name} does not match its topology fact."
        );
    }

    private static void Require(bool condition, string message)
    {
        if (!condition)
        {
            throw Invalid(message);
        }
    }

    private static InvalidOperationException Invalid(string message)
    {
        return new InvalidOperationException(message);
    }
}
