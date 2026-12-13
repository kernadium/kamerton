using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Engine.ScalarSemantics;

namespace Kamerton.Educational.Engine.Capability;

/// <summary>One engine-owned dtype capability decision without protocol DTOs.</summary>
/// <param name="DType">The existing storage dtype, not an execution-profile admission.</param>
/// <param name="TypePresent">Whether the storage representation exists.</param>
/// <param name="LibraryAccelerated">Whether this engine reports library acceleration for the dtype.</param>
/// <param name="NativeMatrixCoreOnThisDevice">Whether this engine reports a native matrix-core route.</param>
public readonly record struct EducationalDTypeCapability(
    ElementDType DType,
    bool TypePresent,
    CapabilityAnswer LibraryAccelerated,
    CapabilityAnswer NativeMatrixCoreOnThisDevice
);

/// <summary>Immutable capability values produced by the educational engine.</summary>
public sealed class EducationalCapabilitySnapshot
{
    private readonly EducationalDTypeCapability[] dtypeCapabilities;

    internal EducationalCapabilitySnapshot(
        StrictScalarSemanticsAssessment strictScalarAssessment,
        EducationalDTypeCapability[] dtypeCapabilities,
        bool runtimeTopologyExposed,
        bool vectorInstructionRoutePresent,
        bool softwareManagedSharedMemoryRoutePresent
    )
    {
        StrictScalarAssessment = strictScalarAssessment
            ?? throw new ArgumentNullException(nameof(strictScalarAssessment));
        ArgumentNullException.ThrowIfNull(dtypeCapabilities);
        this.dtypeCapabilities = (EducationalDTypeCapability[])dtypeCapabilities.Clone();
        RuntimeTopologyExposed = runtimeTopologyExposed;
        VectorInstructionRoutePresent = vectorInstructionRoutePresent;
        SoftwareManagedSharedMemoryRoutePresent = softwareManagedSharedMemoryRoutePresent;
    }

    /// <summary>Gets the complete immutable dtype facts; type presence alone does not authorize execution.</summary>
    public ReadOnlySpan<EducationalDTypeCapability> DtypeCapabilities => dtypeCapabilities;

    /// <summary>Gets whether this engine exposes runtime topology values.</summary>
    public bool RuntimeTopologyExposed { get; }

    /// <summary>Gets whether this engine has a software-managed shared-memory route.</summary>
    public bool SoftwareManagedSharedMemoryRoutePresent { get; }

    /// <summary>Gets this engine's observed strict-scalar battery decision, not whole-engine certification.</summary>
    public bool StrictScalarSemanticsSupported => StrictScalarAssessment.IsSupported;

    internal StrictScalarSemanticsAssessment StrictScalarAssessment { get; }

    /// <summary>Gets whether this engine has a vector-instruction route.</summary>
    public bool VectorInstructionRoutePresent { get; }
}
