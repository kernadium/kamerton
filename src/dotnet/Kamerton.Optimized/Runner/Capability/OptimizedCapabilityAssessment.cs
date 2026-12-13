using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Capability;
using Kamerton.Optimized.Runner.Executions;

namespace Kamerton.Optimized.Runner.Capability;

/// <summary>One executed capability assessment for dotnet_optimized's exact SIMD route.</summary>
internal sealed class OptimizedCapabilityAssessment
{
    internal const string NotExposedReasonCode = "runtime_query_not_exposed";
    internal const string VectorProbeOperationId = "simd_add";

    private static readonly ReadOnlyCollection<string> TopologyFactIds = Array.AsReadOnly([
        "compute_unit_count",
        "cache_hierarchy.l1.capacity",
        "cache_hierarchy.l1.line_size",
        "cache_hierarchy.l2.capacity",
        "cache_hierarchy.l2.line_size",
        "cache_hierarchy.llc.capacity",
        "cache_hierarchy.llc.line_size",
    ]);

    private readonly ReadOnlyCollection<DtypeCapabilityRow> dtypeRows;

    internal OptimizedCapabilityAssessment(CapabilityDeviceKey deviceKey, OptimizedCapabilitySnapshot snapshot)
    {
        DeviceKey = deviceKey ?? throw new ArgumentNullException(nameof(deviceKey));
        ArgumentNullException.ThrowIfNull(snapshot);
        if (snapshot.RuntimeTopologyExposed)
        {
            throw new ArgumentException(
                "dotnet_optimized has no runtime topology values to publish.",
                nameof(snapshot)
            );
        }

        dtypeRows = CreateDtypeRows(snapshot);
        VectorInstructionRoutePresent = snapshot.VectorInstructionRoutePresent;
        SoftwareManagedSharedMemoryRoutePresent = snapshot.SoftwareManagedSharedMemoryRoutePresent;
        VectorLaneCount = snapshot.VectorLaneCount;
        ExecutedVectorChunkCount = snapshot.ExecutedVectorChunkCount;
        InstructionMechanism = snapshot.ResolvedKernelRoute?.ResolvedRouteIdentity;
        ScalarAssessment = snapshot.StrictScalarAssessment;
    }

    internal CapabilityDeviceKey DeviceKey { get; }

    internal OptimizedStrictScalarAssessment ScalarAssessment { get; }

    internal IReadOnlyList<DtypeCapabilityRow> DtypeRows => dtypeRows;

    internal string? InstructionMechanism { get; }

    internal int? ExecutedVectorChunkCount { get; }

    internal bool SoftwareManagedSharedMemoryRoutePresent { get; }

    internal int? VectorLaneCount { get; }

    internal bool VectorInstructionRoutePresent { get; }

    internal static IReadOnlyList<string> NotExposedTopologyFactIds => TopologyFactIds;

    internal static OptimizedCapabilityAssessment Evaluate(ExecutionConfiguration execution)
    {
        ExecutionConfiguration resolved = OptimizedExecutionConfigurationMapper.ToProtocol(execution);
        CapabilityDeviceKey deviceKey = new(
            resolved.EngineId,
            resolved.BackendId,
            resolved.ProviderId,
            resolved.DeviceId,
            TargetIdentity.ObserveCurrentRuntime()
        );
        OptimizedCapabilitySnapshot snapshot = OptimizedCapabilities.QueryCapabilities(resolved);
        return new OptimizedCapabilityAssessment(deviceKey, snapshot);
    }

    internal CapabilityAnswer PredicateValue(CapabilityPredicateRegistration registration)
    {
        ArgumentNullException.ThrowIfNull(registration);
        if (
            !string.Equals(
                registration.ProviderRouteId,
                CapabilityRegistry.DotNetOptimizedVectorInstructionRoutePresent.ProviderRouteId,
                StringComparison.Ordinal
            )
        )
        {
            throw new ArgumentException(
                "Capability predicate is outside the optimized SIMD route.",
                nameof(registration)
            );
        }

        if (registration.Dtype is not null)
        {
            DtypeCapabilityRow dtype = dtypeRows[DtypeIndex(registration.Dtype)];
            return dtype.ValueForPredicateKind(registration.PredicateKind);
        }

        return registration.PredicateKind switch
        {
            "execution_environment_strict_scalar_semantics" => ScalarAssessment.IsSupported,
            "vector_instruction_route_present" => VectorInstructionRoutePresent,
            "software_managed_shared_memory_route_present" => SoftwareManagedSharedMemoryRoutePresent,
            _ => throw new InvalidOperationException(
                "Capability predicate is outside the optimized provider denominator."
            ),
        };
    }

    private static int DtypeIndex(string dtype)
    {
        return dtype switch
        {
            "bf16" => 0,
            "fp32" => 1,
            _ => throw new ArgumentException("Dtype is outside the capability denominator."),
        };
    }

    private static ReadOnlyCollection<DtypeCapabilityRow> CreateDtypeRows(OptimizedCapabilitySnapshot snapshot)
    {
        DtypeCapabilityRow[] rows = new DtypeCapabilityRow[snapshot.DtypeCapabilities.Count];
        for (int index = 0; index < rows.Length; index++)
        {
            OptimizedDTypeCapability capability = snapshot.DtypeCapabilities[index];
            rows[index] = new DtypeCapabilityRow(
                ElementDTypeContract.GetId(capability.DType),
                capability.TypePresent,
                capability.LibraryAccelerated,
                capability.NativeMatrixCoreOnThisDevice
            );
        }

        return Array.AsReadOnly(rows);
    }
}
