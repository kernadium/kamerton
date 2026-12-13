using System;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Engine.Capability;
using Kamerton.Educational.Engine.ScalarSemantics;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Training;
using Kamerton.Educational.Tests.TrainingState;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>
/// Native capability discovery exposes dotnet_educational's existing decisions without creating training state.
/// </summary>
public sealed class EducationalExecutionCapabilityTests
{
    /// <summary>
    /// The non-friend entrypoint observes the same scalar profile and leaves existing backward authority untouched.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public void ShouldReturnExistingEngineFactsWhenNativeCapabilitiesAreQueried(bool bfloat16)
    {
        // Given: An admitted profile and a live owner's unrelated current gradients and cache.
        ExecutionConfiguration execution = Execution(bfloat16);
        EducationalCapabilitySnapshot expected = EducationalCapabilities.QueryCapabilities(
            ExecutionConfigurationMapper.FromProtocol(execution)
        );
        EducationalExecution native = Training(bfloat16: bfloat16);
        EducationalTrainingSnapshot before = TrainingStateCheckpointTestData.Owner(native).Snapshot;
        EducationalExecutionBackwardResult gradients = native.Backward(
            Workload(false),
            native.Forward(Workload(false), Input(), "gradients", Target(false), retainActivationCache: true),
            Target(false),
            "gradients"
        );
        EducationalExecutionForwardResult cache = native.Forward(
            Workload(false),
            Input(),
            "retained",
            Target(false),
            retainActivationCache: true
        );

        // When: The public factory queries capability facts without receiving a graph or optimizer owner.
        EducationalCapabilitySnapshot actual = EducationalExecutionPublicConsumer.Query(bfloat16);

        // Then: Every public fact matches the engine and its existing witnesses; no execution authority changes.
        Assert.Equal(expected.DtypeCapabilities.ToArray(), actual.DtypeCapabilities.ToArray());
        Assert.Equal(
            expected.StrictScalarAssessment.WitnessResults.ToArray(),
            actual.StrictScalarAssessment.WitnessResults.ToArray()
        );
        Assert.Equal(expected.StrictScalarAssessment.IsSupported, actual.StrictScalarSemanticsSupported);
        Assert.Equal(expected.RuntimeTopologyExposed, actual.RuntimeTopologyExposed);
        Assert.Equal(expected.VectorInstructionRoutePresent, actual.VectorInstructionRoutePresent);
        Assert.Equal(expected.SoftwareManagedSharedMemoryRoutePresent, actual.SoftwareManagedSharedMemoryRoutePresent);
        EducationalDTypeCapability[] copy = actual.DtypeCapabilities.ToArray();
        copy[0] = copy[0] with { LibraryAccelerated = true };
        Assert.True(actual.DtypeCapabilities[0].LibraryAccelerated.IsNotClaimed);
        Assert.Same(before, TrainingStateCheckpointTestData.Owner(native).Snapshot);
        Assert.NotNull(native.Backward(Workload(false), cache, Target(false), "retained"));
        Assert.Equal(1UL, native.ApplyOptimizer(gradients).UpdateCount);
        Assert.Empty(typeof(EducationalCapabilitySnapshot).GetConstructors());
    }

    /// <summary>Exact configuration admission still precedes a native observation.</summary>
    [Fact]
    public void ShouldRefuseWithoutSubstitutionWhenNativeCapabilityConfigurationIsInvalid()
    {
        // Given: The real public scalar profile and mismatched engine or storage identities.
        ExecutionConfiguration valid = EducationalExecution.Float32Route;

        // When: Null, foreign-engine and mixed-dtype inputs reach the existing mapper.
        Assert.Throws<ArgumentNullException>(() => EducationalExecution.QueryCapabilities(null!));
        Assert.ThrowsAny<ArgumentException>(() =>
            EducationalExecution.QueryCapabilities(valid with { EngineId = "dotnet_optimized" })
        );
        Assert.ThrowsAny<ArgumentException>(() =>
            EducationalExecution.QueryCapabilities(valid with { StorageDtype = "bf16" })
        );

        // Then: A later valid query still reports scalar facts, not a substituted vector route.
        Assert.False(EducationalExecution.QueryCapabilities(valid).VectorInstructionRoutePresent);
    }

    /// <summary>A failed existing witness remains a false native predicate rather than a profile-name claim.</summary>
    [Fact]
    public void ShouldReportFalseWhenExistingScalarAssessmentContainsAFailedWitness()
    {
        // Given: One observed battery with a deliberate mismatching observation in its existing test seam.
        EducationalCapabilitySnapshot observed = EducationalExecution.QueryCapabilities(
            EducationalExecution.Float32Route
        );
        StrictScalarSemanticsAssessment scalar = observed.StrictScalarAssessment;
        StrictScalarWitnessResult[] rows = scalar.WitnessResults.ToArray();
        rows[0] = rows[0] with { ObservedBits = rows[0].ExpectedBits ^ 1UL };
        StrictScalarSemanticsAssessment failed = new(
            rows,
            scalar.BatteryRevision,
            scalar.ExecutedRuntimeIdentity,
            scalar.FixtureIdentity
        );

        // When: The existing engine result captures that assessment without reclassifying it.
        EducationalCapabilitySnapshot snapshot = new(failed, observed.DtypeCapabilities.ToArray(), false, false, false);

        // Then: The public predicate is the exact underlying false decision.
        Assert.Same(failed, snapshot.StrictScalarAssessment);
        Assert.False(snapshot.StrictScalarSemanticsSupported);
    }
}
