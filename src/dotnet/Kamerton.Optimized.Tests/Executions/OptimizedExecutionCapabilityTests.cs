using System;
using System.Collections.Generic;
using System.Numerics;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Capability;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Capability;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Training;
using Kamerton.Optimized.Tests.Graph;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>
/// Native capability discovery retains dotnet_optimized's existing SIMD and independent scalar observations.
/// </summary>
public sealed class OptimizedExecutionCapabilityTests
{
    /// <summary>
    /// Capabilities can be queried before typed graph creation without changing a separate owner's state or cache.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public void ShouldReturnExistingEngineFactsWhenNativeCapabilitiesAreQueried(bool bfloat16)
    {
        // Given: An exact requested route and a separate current training owner.
        ExecutionConfiguration execution = bfloat16 ? Execution<BFloat16>() : Execution<float>();
        OptimizedCapabilitySnapshot expected = OptimizedCapabilities.QueryCapabilities(execution);
        OptimizedExecution<float> native = Training<float>();
        OptimizedTrainingSnapshot<float> before = Owner(native).Snapshot;
        TensorViewBinding input = View<float>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        OptimizedExecutionBackwardResult<float> gradients = native.Backward(
            Workload(Target<float>(false), false),
            native.Forward(
                Workload(input, false),
                input,
                "gradients",
                ForwardTarget(input, false),
                retainActivationCache: true
            ),
            Target<float>(false),
            "gradients"
        );
        OptimizedExecutionForwardResult<float> cache = native.Forward(
            Workload(input, false),
            input,
            "retained",
            ForwardTarget(input, false),
            retainActivationCache: true
        );

        // When: The non-friend factory executes the already-defined capability observations.
        OptimizedCapabilitySnapshot actual = OptimizedExecutionPublicConsumer.Query(bfloat16);

        // Then: Public facts match the engine, immutable rows cannot be edited, and old training authority remains
        // usable.
        Assert.Equal(expected.DtypeCapabilities, actual.DtypeCapabilities);
        Assert.Equal(
            expected.StrictScalarAssessment.ObservedBits.ToArray(),
            actual.StrictScalarAssessment.ObservedBits.ToArray()
        );
        Assert.Equal(expected.StrictScalarAssessment.IsSupported, actual.StrictScalarSemanticsSupported);
        Assert.Equal(expected.RuntimeTopologyExposed, actual.RuntimeTopologyExposed);
        Assert.Equal(expected.VectorInstructionRoutePresent, actual.VectorInstructionRoutePresent);
        Assert.Equal(expected.SoftwareManagedSharedMemoryRoutePresent, actual.SoftwareManagedSharedMemoryRoutePresent);
        Assert.Equal(expected.VectorLaneCount, actual.VectorLaneCount);
        Assert.Equal(expected.ExecutedVectorChunkCount, actual.ExecutedVectorChunkCount);
        Assert.Equal(expected.ResolvedKernelRoute?.ResolvedRouteIdentity, actual.InstructionMechanism);
        IList<OptimizedDTypeCapability> rows = Assert.IsAssignableFrom<IList<OptimizedDTypeCapability>>(
            actual.DtypeCapabilities
        );
        Assert.Throws<NotSupportedException>(() => rows[0] = rows[0] with { LibraryAccelerated = true });
        Assert.Same(before, Owner(native).Snapshot);
        Assert.NotNull(native.Backward(Workload(Target<float>(false), false), cache, Target<float>(false), "retained"));
        Assert.Equal(1UL, native.ApplyOptimizer(gradients).UpdateCount);
        Assert.Empty(typeof(OptimizedCapabilitySnapshot).GetConstructors());
    }

    /// <summary>
    /// Capability discovery cannot turn mixed or foreign execution identities into registered profiles.
    /// </summary>
    [Fact]
    public void ShouldRefuseWithoutSubstitutionWhenNativeCapabilityConfigurationIsInvalid()
    {
        // Given: The exact existing dotnet_optimized route.
        ExecutionConfiguration valid = Execution<float>();

        // When: Null, foreign-engine and mixed-dtype requests are passed through the native boundary.
        Assert.Throws<ArgumentNullException>(() => OptimizedExecution.QueryCapabilities(null!));
        Assert.Throws<ArgumentException>(() =>
            OptimizedExecution.QueryCapabilities(valid with { EngineId = "dotnet_educational" })
        );
        Assert.Throws<ArgumentException>(() =>
            OptimizedExecution.QueryCapabilities(valid with { StorageDtype = "bf16" })
        );

        // Then: The canonical requested route remains independently queryable.
        Assert.Equal(
            OptimizedCapabilities.QueryCapabilities(valid).VectorInstructionRoutePresent,
            OptimizedExecution.QueryCapabilities(valid).VectorInstructionRoutePresent
        );
    }

    /// <summary>The public and protocol-facing projections consume the same already-observed scalar decision.</summary>
    [Fact]
    public void ShouldPreserveFalseScalarDecisionWhenRunnerMapsTheEngineSnapshot()
    {
        // Given: One false existing scalar assessment created through its established observation seam.
        OptimizedCapabilitySnapshot observed = OptimizedExecution.QueryCapabilities(Execution<float>());
        ulong[] bits = observed.StrictScalarAssessment.ObservedBits.ToArray();
        bits[0] = OptimizedStrictScalarAssessment.ExpectedBitsAt(0) ^ 1UL;
        OptimizedStrictScalarAssessment failed = new(bits, observed.StrictScalarAssessment.RuntimeIdentity);
        OptimizedCapabilitySnapshot snapshot = new(
            [.. observed.DtypeCapabilities],
            observed.RuntimeTopologyExposed,
            observed.VectorInstructionRoutePresent,
            observed.SoftwareManagedSharedMemoryRoutePresent,
            observed.VectorLaneCount,
            observed.ExecutedVectorChunkCount,
            observed.ResolvedKernelRoute,
            failed
        );
        OptimizedCapabilityAssessment current = OptimizedCapabilityAssessment.Evaluate(Execution<float>());

        // When: Runner projection receives the existing engine snapshot instead of rerunning its battery.
        OptimizedCapabilityAssessment projected = new(current.DeviceKey, snapshot);

        // Then: Both native and process-facing values retain exactly the same false assessment object.
        Assert.False(snapshot.StrictScalarSemanticsSupported);
        Assert.Same(failed, projected.ScalarAssessment);
        Assert.False(projected.ScalarAssessment.IsSupported);
    }
}
