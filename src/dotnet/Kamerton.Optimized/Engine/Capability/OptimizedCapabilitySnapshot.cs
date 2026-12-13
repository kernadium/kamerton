using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Kernels.Kernel;

namespace Kamerton.Optimized.Engine.Capability;

/// <summary>One dotnet_optimized-owned dtype capability decision.</summary>
/// <param name="DType">The existing storage dtype, not an execution-profile admission.</param>
/// <param name="TypePresent">Whether the storage representation exists.</param>
/// <param name="LibraryAccelerated">Whether this engine reports library acceleration for the dtype.</param>
/// <param name="NativeMatrixCoreOnThisDevice">Whether this engine reports a native matrix-core route.</param>
public readonly record struct OptimizedDTypeCapability(
    ElementDType DType,
    bool TypePresent,
    CapabilityAnswer LibraryAccelerated,
    CapabilityAnswer NativeMatrixCoreOnThisDevice
);

/// <summary>Immutable facts observed for the exact optimized .NET execution route.</summary>
public sealed class OptimizedCapabilitySnapshot
{
    private readonly ReadOnlyCollection<OptimizedDTypeCapability> dtypeCapabilities;

    internal OptimizedCapabilitySnapshot(
        OptimizedDTypeCapability[] dtypeCapabilities,
        bool runtimeTopologyExposed,
        bool vectorInstructionRoutePresent,
        bool softwareManagedSharedMemoryRoutePresent,
        int? vectorLaneCount,
        int? executedVectorChunkCount,
        KernelExecutionRoute? resolvedKernelRoute,
        OptimizedStrictScalarAssessment strictScalarAssessment
    )
    {
        StrictScalarAssessment = strictScalarAssessment
            ?? throw new ArgumentNullException(nameof(strictScalarAssessment));
        ArgumentNullException.ThrowIfNull(dtypeCapabilities);
        OptimizedDTypeCapability[] capturedCapabilities = (OptimizedDTypeCapability[])dtypeCapabilities.Clone();
        ValidateDTypeCapabilities(capturedCapabilities, vectorInstructionRoutePresent);
        ValidateVectorRoute(
            vectorInstructionRoutePresent,
            vectorLaneCount,
            executedVectorChunkCount,
            resolvedKernelRoute
        );
        this.dtypeCapabilities = Array.AsReadOnly(capturedCapabilities);
        RuntimeTopologyExposed = runtimeTopologyExposed;
        VectorInstructionRoutePresent = vectorInstructionRoutePresent;
        SoftwareManagedSharedMemoryRoutePresent = softwareManagedSharedMemoryRoutePresent;
        VectorLaneCount = vectorLaneCount;
        ExecutedVectorChunkCount = executedVectorChunkCount;
        ResolvedKernelRoute = resolvedKernelRoute;
    }

    /// <summary>Gets immutable dtype facts; type presence alone does not authorize a graph execution profile.</summary>
    public IReadOnlyList<OptimizedDTypeCapability> DtypeCapabilities => dtypeCapabilities;

    /// <summary>Gets whether this engine exposes runtime topology values.</summary>
    public bool RuntimeTopologyExposed { get; }

    /// <summary>Gets whether this engine has a software-managed shared-memory route.</summary>
    public bool SoftwareManagedSharedMemoryRoutePresent { get; }

    /// <summary>Gets whether the existing SIMD route is available on the observed host.</summary>
    public bool VectorInstructionRoutePresent { get; }

    /// <summary>Gets the observed SIMD lane count, or null when no vector route exists.</summary>
    public int? VectorLaneCount { get; }

    /// <summary>Gets the count from this engine's existing executed vector probe, or null when unavailable.</summary>
    public int? ExecutedVectorChunkCount { get; }

    /// <summary>Gets the existing resolved instruction-mechanism identity without exposing kernel internals.</summary>
    public string? InstructionMechanism => ResolvedKernelRoute?.ResolvedRouteIdentity;

    /// <summary>
    /// Gets this engine's independently observed scalar-battery decision, not whole-engine certification.
    /// </summary>
    public bool StrictScalarSemanticsSupported => StrictScalarAssessment.IsSupported;

    internal OptimizedStrictScalarAssessment StrictScalarAssessment { get; }

    internal KernelExecutionRoute? ResolvedKernelRoute { get; }

    private static void ValidateDTypeCapabilities(
        ReadOnlySpan<OptimizedDTypeCapability> capabilities,
        bool vectorInstructionRoutePresent
    )
    {
        ReadOnlySpan<ElementDType> expectedDTypes = [ElementDType.BFloat16, ElementDType.Binary32];
        if (capabilities.Length != expectedDTypes.Length)
        {
            throw new ArgumentException(
                "Capability snapshot must contain the complete graph-dtype denominator.",
                nameof(capabilities)
            );
        }

        for (int index = 0; index < capabilities.Length; index++)
        {
            OptimizedDTypeCapability capability = capabilities[index];
            if (
                capability.DType != expectedDTypes[index]
                || capability.NativeMatrixCoreOnThisDevice.IsTrue
                || (index == 0 && !capability.LibraryAccelerated.IsNotClaimed)
            )
            {
                throw new ArgumentException(
                    "Capability rows contradict the closed dotnet_optimized SIMD route.",
                    nameof(capabilities)
                );
            }
        }

        if (capabilities[1].LibraryAccelerated != vectorInstructionRoutePresent)
        {
            throw new ArgumentException(
                "The fp32 acceleration row must equal vector-route availability.",
                nameof(capabilities)
            );
        }
    }

    private static void ValidateVectorRoute(
        bool vectorInstructionRoutePresent,
        int? vectorLaneCount,
        int? executedVectorChunkCount,
        KernelExecutionRoute? resolvedKernelRoute
    )
    {
        if (vectorInstructionRoutePresent)
        {
            if (
                vectorLaneCount is null or <= 1
                || executedVectorChunkCount is null or <= 0
                || resolvedKernelRoute is null
                || resolvedKernelRoute.LaneCount != vectorLaneCount
            )
            {
                throw new ArgumentException("A present vector route requires one matching multi-lane kernel route.");
            }

            return;
        }

        if (vectorLaneCount is not null || executedVectorChunkCount is not null || resolvedKernelRoute is not null)
        {
            throw new ArgumentException("An absent vector route cannot report execution evidence or a resolved route.");
        }
    }
}
