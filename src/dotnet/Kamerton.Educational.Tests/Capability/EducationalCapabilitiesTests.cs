using System;
using System.Linq;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine.Capability;
using Kamerton.Educational.Engine.ScalarSemantics;
using Xunit;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Verifies capability decisions are owned by the engine facade.</summary>
public sealed class EducationalCapabilitiesTests
{
    /// <summary>Verifies every admitted profile receives the complete scalar capability result.</summary>
    [Theory]
    [InlineData((int)EducationalExecutionProfile.Fp32Diagnostic, Label = "fp32-diagnostic")]
    [InlineData((int)EducationalExecutionProfile.Bfloat16Conformance, Label = "bfloat16-conformance")]
    public void ShouldReturnCompleteScalarAssessmentWhenProfileIsAdmitted(int profileValue)
    {
        // Given: One engine-internal admitted execution profile.
        ValidatedExecutionConfiguration execution = new((EducationalExecutionProfile)profileValue);

        // When: The engine evaluates its own capability operation.
        EducationalCapabilitySnapshot snapshot = EducationalCapabilities.QueryCapabilities(execution);

        // Then: The complete dtype and provider decisions are returned without protocol DTOs.
        Assert.Equal(
            [ElementDType.BFloat16, ElementDType.Binary32],
            snapshot.DtypeCapabilities.ToArray().Select(capability => capability.DType)
        );
        Assert.All(snapshot.DtypeCapabilities.ToArray(), capability =>
        {
            Assert.True(capability.TypePresent);
            Assert.True(capability.LibraryAccelerated.IsNotClaimed);
            Assert.True(capability.NativeMatrixCoreOnThisDevice.IsNotClaimed);
        });
        Assert.False(snapshot.RuntimeTopologyExposed);
        Assert.False(snapshot.VectorInstructionRoutePresent);
        Assert.False(snapshot.SoftwareManagedSharedMemoryRoutePresent);
        Assert.Equal(StrictScalarSemantics.WitnessCount, snapshot.StrictScalarAssessment.WitnessResults.Length);
    }

    /// <summary>Verifies an impossible profile cannot acquire capability values.</summary>
    [Fact]
    public void ShouldRejectCapabilityAssessmentWhenProfileIsUnknown()
    {
        // Given: A profile value outside the closed engine configuration set.
        ValidatedExecutionConfiguration execution = new((EducationalExecutionProfile)int.MaxValue);

        // When: The engine attempts to evaluate that impossible route.
        void Query()
        {
            _ = EducationalCapabilities.QueryCapabilities(execution);
        }

        // Then: No capability snapshot is produced for an unregistered route.
        Assert.Throws<ArgumentOutOfRangeException>(Query);
    }
}
