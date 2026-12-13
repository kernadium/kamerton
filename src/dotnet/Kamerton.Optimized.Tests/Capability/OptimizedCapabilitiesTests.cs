using System;
using System.Linq;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Capability;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;
using OptimizedKernelSet = Kamerton.Optimized.Kernels.KernelSet.OptimizedKernelSet<float>;

namespace Kamerton.Optimized.Tests.Capability;

/// <summary>Verifies dotnet_optimized reports only facts observed for its resolved SIMD route.</summary>
public sealed class OptimizedCapabilitiesTests
{
    /// <summary>Verifies the complete graph-dtype denominator and exact SIMD route.</summary>
    [Fact]
    public void ShouldReportResolvedSimdFactsWhenCapabilitiesAreQueried()
    {
        // Given: The validated dotnet_optimized configuration admitted by the optimized kernel set.
        OptimizedKernelSet kernels = CreateKernelSet();

        // When: The engine evaluates capabilities for that exact route.
        OptimizedCapabilitySnapshot snapshot = OptimizedCapabilities.QueryCapabilities(CreateConfiguration());

        // Then: All graph dtypes are present, while only fp32 has this accelerated route.
        Assert.Equal(
            [ElementDType.BFloat16, ElementDType.Binary32],
            snapshot.DtypeCapabilities.Select(capability => capability.DType)
        );
        Assert.All(snapshot.DtypeCapabilities, capability =>
        {
            Assert.True(capability.TypePresent);
            Assert.True(capability.NativeMatrixCoreOnThisDevice.IsNotClaimed);
        });
        Assert.True(snapshot.DtypeCapabilities[0].LibraryAccelerated.IsNotClaimed);
        Assert.True(snapshot.DtypeCapabilities[1].LibraryAccelerated.IsTrue);
        Assert.True(snapshot.VectorInstructionRoutePresent);
        Assert.Equal(SimdExecution.LaneCount, snapshot.VectorLaneCount);
        Assert.Equal(1, snapshot.ExecutedVectorChunkCount);
        Assert.NotNull(snapshot.ResolvedKernelRoute);
        Assert.Equal(kernels.Route.ResolvedRouteIdentity, snapshot.ResolvedKernelRoute.ResolvedRouteIdentity);
        Assert.False(snapshot.RuntimeTopologyExposed);
        Assert.False(snapshot.SoftwareManagedSharedMemoryRoutePresent);
    }

    /// <summary>Verifies callers cannot recover and mutate the captured capability array.</summary>
    [Fact]
    public void ShouldRejectMutableArrayCastWhenCapabilitiesAreReturned()
    {
        // Given: One immutable capability snapshot.
        OptimizedCapabilitySnapshot snapshot = OptimizedCapabilities.QueryCapabilities(CreateConfiguration());

        // When: A caller attempts to recover the mutable array representation.
        OptimizedDTypeCapability[]? mutable = snapshot.DtypeCapabilities as OptimizedDTypeCapability[];

        // Then: The snapshot exposes no mutable array.
        Assert.Null(mutable);
    }

    /// <summary>Verifies capability discovery can report an unavailable SIMD route.</summary>
    [Fact]
    public void ShouldReportAbsentRouteWhenObservedHostHasNoSimd()
    {
        // Given: A pure observation that the configured host route is unavailable.
        bool vectorRoutePresent = false;

        // When: Capability composition receives the observed absence.
        OptimizedCapabilitySnapshot snapshot = OptimizedCapabilities.FromObservedRoute(
            CreateConfiguration(),
            vectorRoutePresent,
            vectorLaneCount: null
        );

        // Then: No accelerated dtype, lane count, or resolved route is invented.
        Assert.False(snapshot.VectorInstructionRoutePresent);
        Assert.Null(snapshot.VectorLaneCount);
        Assert.Null(snapshot.ExecutedVectorChunkCount);
        Assert.Null(snapshot.ResolvedKernelRoute);
        Assert.True(snapshot.DtypeCapabilities[0].LibraryAccelerated.IsNotClaimed);
        Assert.True(snapshot.DtypeCapabilities[1].LibraryAccelerated.IsFalse);
    }

    /// <summary>Verifies inconsistent vector and dtype facts fail at snapshot construction.</summary>
    [Theory]
    [InlineData(0, Label = "noncanonical_dtype_order")]
    [InlineData(1, Label = "unsupported_bfloat16_acceleration")]
    [InlineData(2, Label = "present_route_without_lane_or_kernel")]
    [InlineData(3, Label = "absent_route_with_lane")]
    [InlineData(4, Label = "absent_route_with_fp32_acceleration")]
    [InlineData(5, Label = "present_route_without_execution_counter")]
    public void ShouldRejectWhenCapabilityFactsContradictEachOther(int mutation)
    {
        // Given: One mutation of the otherwise complete dotnet_optimized capability facts.
        bool present = mutation is 0 or 1 or 2 or 5;
        OptimizedDTypeCapability[] rows = CompleteRows(fp32Accelerated: present || mutation == 4);
        if (mutation == 0)
        {
            (rows[0], rows[1]) = (rows[1], rows[0]);
        }
        else if (mutation == 1)
        {
            rows[0] = rows[0] with { LibraryAccelerated = true };
        }

        int? laneCount = mutation switch
        {
            0 or 1 or 5 => SimdExecution.LaneCount,
            3 => 2,
            _ => null,
        };
        KernelExecutionRoute? route = mutation is 0 or 1 or 5 ? CreateKernelSet().Route : null;

        // When: The immutable snapshot validates the cross-field relationship.
        void Construct()
        {
            _ = new OptimizedCapabilitySnapshot(
                rows,
                runtimeTopologyExposed: false,
                vectorInstructionRoutePresent: present,
                softwareManagedSharedMemoryRoutePresent: false,
                vectorLaneCount: laneCount,
                executedVectorChunkCount: present && mutation != 5 ? 1 : null,
                resolvedKernelRoute: route,
                strictScalarAssessment: OptimizedStrictScalarAssessment.Evaluate()
            );
        }

        // Then: No contradictory capability snapshot can escape.
        Assert.Throws<ArgumentException>(Construct);
    }

    private static OptimizedDTypeCapability[] CompleteRows(bool fp32Accelerated)
    {
        return
        [
            new(ElementDType.BFloat16, true, CapabilityAnswer.NotClaimed, false),
            new(ElementDType.Binary32, true, fp32Accelerated, false),
        ];
    }
}
