using System;
using System.Globalization;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Runner;
using Xunit;

namespace Kamerton.Optimized.Tests.Capability;

/// <summary>Tests dotnet_optimized's actual scalar execution and fail-closed provider admission.</summary>
public sealed class OptimizedStrictScalarAssessmentTests
{
    /// <summary>Checks the actual executing engine's complete store/FMA/rounding/math battery.</summary>
    [Fact]
    public void ShouldAdmitOwnProviderWhenEveryRuntimeWitnessPasses()
    {
        // Given: the executing dotnet_optimized mechanism and its canonical fixture, without an dotnet_educational
        // predicate.
        StrictNormalMathProviderAdmission admission = StrictNormalMathProviderAdmission.AssessExecutionEnvironment();

        // When: its own executed observation admits initialization math.
        string providerIdentity = admission.AdmitProvider().Identity;

        // Then: every witness is retained, matched, and bound to dotnet_optimized's own route-qualified registration.
        Assert.True(admission.PredicateValue);
        Assert.Null(admission.Refusal);
        Assert.Equal(25, admission.Assessment.ObservedBits.Length);
        Assert.EndsWith(
            "|workers=" + ProcessorTopology.DefaultWorkerCount.ToString(CultureInfo.InvariantCulture),
            admission.Assessment.RuntimeIdentity,
            StringComparison.Ordinal
        );
        Assert.EndsWith(OptimizedStrictScalarAssessment.BatteryRevision, providerIdentity, StringComparison.Ordinal);
        Assert.StartsWith(
            "dotnet_optimized.",
            CapabilityRegistry.DotNetOptimizedStrictScalarSemantics.PredicateId,
            StringComparison.Ordinal
        );
        for (int index = 0; index < OptimizedStrictScalarAssessment.WitnessCount; index++)
        {
            Assert.Equal(
                OptimizedStrictScalarAssessment.ExpectedBitsAt(index),
                admission.Assessment.ObservedBits[index]
            );
        }
    }

    /// <summary>Checks every single-witness failure refuses before numerical provider use.</summary>
    /// <param name="index">The independently addressed witness ordinal.</param>
    [Theory]
    [InlineData(0, Label = "binary64-store")]
    [InlineData(1, Label = "binary32-store")]
    [InlineData(2, Label = "plain-multiply-add-binary64")]
    [InlineData(3, Label = "fused-multiply-add-binary64")]
    [InlineData(4, Label = "plain-square-sum32")]
    [InlineData(5, Label = "fused-square-sum32")]
    [InlineData(6, Label = "rne-lower")]
    [InlineData(7, Label = "rne-upper")]
    [InlineData(8, Label = "divide-one-third")]
    [InlineData(9, Label = "subnormal-tie-zero")]
    [InlineData(10, Label = "subnormal-tie-even")]
    [InlineData(11, Label = "sqrt-min-subnormal")]
    [InlineData(12, Label = "sqrt-below-one")]
    [InlineData(13, Label = "log-min-subnormal")]
    [InlineData(14, Label = "log-max-subnormal")]
    [InlineData(15, Label = "log-min-normal")]
    [InlineData(16, Label = "log-normal-successor")]
    [InlineData(17, Label = "log-half")]
    [InlineData(18, Label = "log-inverse-sqrt-two")]
    [InlineData(19, Label = "log-one-predecessor")]
    [InlineData(20, Label = "log-one")]
    [InlineData(21, Label = "log-one-successor")]
    [InlineData(22, Label = "log-two")]
    [InlineData(23, Label = "log-ten-successor")]
    [InlineData(24, Label = "log-max-finite")]
    public void ShouldRefuseOwnProviderWhenAnyWitnessDiffers(int index)
    {
        // Given: an actual complete dotnet_optimized observation, with each witness changed independently.
        OptimizedStrictScalarAssessment baseline = OptimizedStrictScalarAssessment.Evaluate();
        ulong[] changed = baseline.ObservedBits.ToArray();
        changed[index] ^= 1;

        // When: dotnet_optimized classifies the altered observation and the caller later mutates its input array.
        OptimizedStrictScalarAssessment failed = new(changed, baseline.RuntimeIdentity);
        changed[index] ^= 1;
        StrictNormalMathProviderAdmission admission = new(failed);

        // Then: the immutable failed result cannot admit a provider or borrow dotnet_educational's refusal identity.
        Assert.False(admission.PredicateValue);
        Assert.NotEqual(changed[index], failed.ObservedBits[index]);
        Assert.Throws<StrictNormalMathProviderRefusedException>(admission.AdmitProvider);
        Assert.Equal(
            CapabilityRegistry.DotNetOptimizedStrictScalarSemantics.PredicateId,
            admission.Refusal!.CapabilityPredicateId
        );
    }

    /// <summary>The predicate rejects each independently addressed malformed observation or witness address.</summary>
    /// <param name="fault">One shape, runtime or address defect.</param>
    [Theory]
    [InlineData("partial", Label = "incomplete-battery")]
    [InlineData("runtime", Label = "absent-runtime-identity")]
    [InlineData("negative", Label = "negative-witness-address")]
    [InlineData("past-end", Label = "past-end-witness-address")]
    public void ShouldRejectObservationWhenWitnessSetOrRuntimeIdentityIsIncomplete(string fault)
    {
        // Given: a complete observed execution.
        OptimizedStrictScalarAssessment baseline = OptimizedStrictScalarAssessment.Evaluate();
        // When: one independently addressed observation defect reaches its owning validator.
        Exception? error = Record.Exception(CreateObservationDefect(fault, baseline));
        // Then: no incomplete observation or out-of-denominator address is interpreted.
        if (fault is "negative" or "past-end")
        {
            Assert.IsType<ArgumentOutOfRangeException>(error);
        }
        else
        {
            Assert.IsType<ArgumentException>(error);
        }
    }

    private static Action CreateObservationDefect(string fault, OptimizedStrictScalarAssessment baseline)
    {
        return fault switch
        {
            "partial" => () =>
                _ = new OptimizedStrictScalarAssessment(baseline.ObservedBits[..^1], baseline.RuntimeIdentity),
            "runtime" => () => _ = new OptimizedStrictScalarAssessment(baseline.ObservedBits, ""),
            "negative" => () => _ = OptimizedStrictScalarAssessment.ExpectedBitsAt(-1),
            "past-end" => () => _ = OptimizedStrictScalarAssessment.ExpectedBitsAt(25),
            _ => () => throw new ArgumentException("Unknown observation defect."),
        };
    }
}
