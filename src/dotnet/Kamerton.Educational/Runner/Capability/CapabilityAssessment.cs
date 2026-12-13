using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine.Capability;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Strict;

namespace Kamerton.Educational.Runner.Capability;

/// <summary>One executed capability assessment for the educational scalar route.</summary>
internal sealed class CapabilityAssessment
{
    internal const string NotExposedReasonCode = "runtime_query_not_exposed";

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

    private CapabilityAssessment(
        CapabilityDeviceKey deviceKey,
        EducationalCapabilitySnapshot engineSnapshot,
        DtypeCapabilityRow[] dtypeRows
    )
    {
        DeviceKey = deviceKey ?? throw new ArgumentNullException(nameof(deviceKey));
        ArgumentNullException.ThrowIfNull(engineSnapshot);
        StrictScalarCapability = new StrictScalarCapabilityBinding(engineSnapshot.StrictScalarAssessment);
        this.dtypeRows = Array.AsReadOnly((DtypeCapabilityRow[])dtypeRows.Clone());
        RuntimeTopologyExposed = engineSnapshot.RuntimeTopologyExposed;
        VectorInstructionRoutePresent = engineSnapshot.VectorInstructionRoutePresent;
        SoftwareManagedSharedMemoryRoutePresent = engineSnapshot.SoftwareManagedSharedMemoryRoutePresent;
    }

    internal CapabilityDeviceKey DeviceKey { get; }

    internal IReadOnlyList<DtypeCapabilityRow> DtypeRows => dtypeRows;

    internal bool RuntimeTopologyExposed { get; }

    internal bool SoftwareManagedSharedMemoryRoutePresent { get; }

    internal StrictScalarCapabilityBinding StrictScalarCapability { get; }

    internal bool VectorInstructionRoutePresent { get; }

    internal static IReadOnlyList<string> NotExposedTopologyFactIds => TopologyFactIds;

    internal static CapabilityAssessment Evaluate(ValidatedExecutionConfiguration execution)
    {
        ArgumentNullException.ThrowIfNull(execution);
        ExecutionConfiguration resolved = ExecutionConfigurationMapper.ToProtocol(execution);
        CapabilityDeviceKey deviceKey = new(
            resolved.EngineId,
            resolved.BackendId,
            resolved.ProviderId,
            resolved.DeviceId,
            TargetIdentity.ObserveCurrentRuntime()
        );
        EducationalCapabilitySnapshot engineSnapshot = EducationalCapabilities.QueryCapabilities(execution);
        DtypeCapabilityRow[] rows = new DtypeCapabilityRow[engineSnapshot.DtypeCapabilities.Length];
        for (int index = 0; index < rows.Length; index++)
        {
            rows[index] = ToProtocol(engineSnapshot.DtypeCapabilities[index]);
        }

        return new CapabilityAssessment(deviceKey, engineSnapshot, rows);
    }

    internal CapabilityAnswer PredicateValue(CapabilityPredicateRegistration registration)
    {
        ArgumentNullException.ThrowIfNull(registration);
        if (ReferenceEquals(registration, CapabilityRegistry.DotNetEducationalStrictScalarSemantics))
        {
            return StrictScalarCapability.PredicateValue;
        }

        if (registration.Dtype is not null)
        {
            DtypeCapabilityRow dtype = dtypeRows[DtypeIndex(registration.Dtype)];
            return dtype.ValueForPredicateKind(registration.PredicateKind);
        }

        return ReferenceEquals(registration, CapabilityRegistry.DotNetEducationalVectorInstructionRoutePresent)
                ? VectorInstructionRoutePresent
            : ReferenceEquals(registration, CapabilityRegistry.DotNetEducationalSoftwareManagedSharedMemoryRoutePresent)
                ? SoftwareManagedSharedMemoryRoutePresent
            : throw new InvalidOperationException("Capability predicate is outside the scalar route.");
    }

    private static DtypeCapabilityRow ToProtocol(EducationalDTypeCapability capability)
    {
        return new DtypeCapabilityRow(
            ElementDTypeContract.GetId(capability.DType),
            capability.TypePresent,
            capability.LibraryAccelerated,
            capability.NativeMatrixCoreOnThisDevice
        );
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
}
