using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;

namespace Kamerton.Optimized.Engine.Capability;

/// <summary>Evaluates facts for dotnet_optimized's hardware-selected fp32 vector mechanism.</summary>
internal static class OptimizedCapabilities
{
    internal static OptimizedCapabilitySnapshot QueryCapabilities(ConfigurationRecord configuration)
    {
        ArgumentNullException.ThrowIfNull(configuration);
        bool vectorRoutePresent = SimdExecution.IsAvailable;
        return FromObservedRoute(
            configuration,
            vectorRoutePresent,
            vectorRoutePresent ? SimdExecution.LaneCount : null
        );
    }

    internal static OptimizedCapabilitySnapshot QueryCapabilities(ExecutionConfiguration execution)
    {
        ArgumentNullException.ThrowIfNull(execution);
        bool vectorRoutePresent = SimdExecution.IsAvailable;
        KernelExecutionRoute? route = vectorRoutePresent ? CaptureRoute(execution) : null;
        int? executedVectorChunkCount = vectorRoutePresent ? ExecuteVectorRouteProbe() : null;
        return CreateSnapshot(
            vectorRoutePresent,
            vectorRoutePresent ? SimdExecution.LaneCount : null,
            executedVectorChunkCount,
            route
        );
    }

    internal static OptimizedCapabilitySnapshot FromObservedRoute(
        ConfigurationRecord configuration,
        bool vectorRoutePresent,
        int? vectorLaneCount
    )
    {
        ArgumentNullException.ThrowIfNull(configuration);
        KernelExecutionRoute? route = vectorRoutePresent ? CaptureRoute(configuration.ExecutionConfiguration) : null;
        int? executedVectorChunkCount = vectorRoutePresent ? ExecuteVectorRouteProbe() : null;
        return CreateSnapshot(vectorRoutePresent, vectorLaneCount, executedVectorChunkCount, route);
    }

    private static OptimizedCapabilitySnapshot CreateSnapshot(
        bool vectorRoutePresent,
        int? vectorLaneCount,
        int? executedVectorChunkCount,
        KernelExecutionRoute? route
    )
    {
        OptimizedDTypeCapability[] dtypeCapabilities =
        [
            EvaluateDType(ElementDType.BFloat16, libraryAccelerated: CapabilityAnswer.NotClaimed),
            EvaluateDType(ElementDType.Binary32, libraryAccelerated: vectorRoutePresent),
        ];
        return new OptimizedCapabilitySnapshot(
            dtypeCapabilities,
            runtimeTopologyExposed: false,
            vectorInstructionRoutePresent: vectorRoutePresent,
            softwareManagedSharedMemoryRoutePresent: false,
            vectorLaneCount,
            executedVectorChunkCount,
            resolvedKernelRoute: route,
            strictScalarAssessment: OptimizedStrictScalarAssessment.Evaluate()
        );
    }

    private static KernelExecutionRoute CaptureRoute(ExecutionConfiguration execution)
    {
        ElementDType storage = execution.StorageDtype == "bf16" ? ElementDType.BFloat16 : ElementDType.Binary32;
        return KernelExecutionRoute.Capture(execution, storage);
    }

    private static int ExecuteVectorRouteProbe()
    {
        int laneCount = SimdExecution.LaneCount;
        float[] left = new float[laneCount];
        float[] right = new float[laneCount];
        float[] result = new float[laneCount];
        Array.Fill(left, 1.0F);
        Array.Fill(right, 2.0F);
        int executedVectorElementCount = SimdExecution.Add(left, right, result);
        int executedVectorChunkCount = executedVectorElementCount / laneCount;
        return
            executedVectorElementCount == laneCount
            && executedVectorChunkCount == 1
            && !Array.Exists(result, value => value != 3.0F)
            ? executedVectorChunkCount
            : throw new InvalidOperationException(
                "The dotnet_optimized SIMD route failed its executed vector-chunk probe."
            );
    }

    private static OptimizedDTypeCapability EvaluateDType(ElementDType dtype, CapabilityAnswer libraryAccelerated)
    {
        _ = ElementDTypeContract.GetStorageElementType(dtype);
        return new OptimizedDTypeCapability(
            dtype,
            TypePresent: true,
            libraryAccelerated,
            NativeMatrixCoreOnThisDevice: CapabilityAnswer.NotClaimed
        );
    }
}
