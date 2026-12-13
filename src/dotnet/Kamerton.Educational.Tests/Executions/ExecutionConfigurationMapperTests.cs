using System;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner.Executions;
using Xunit;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>Verifies the wire-to-internal execution-configuration boundary.</summary>
public sealed class ExecutionConfigurationMapperTests
{
    /// <summary>Verifies both admitted profiles round-trip through the internal typed value.</summary>
    /// <param name="profile">The engine-internal profile.</param>
    [Theory]
    [InlineData("fp32", Label = "fp32")]
    [InlineData("bf16", Label = "bf16")]
    public void ShouldRoundTripProtocolIdentityWhenExecutionProfileIsSupported(string profile)
    {
        // Given: A supported typed profile and its protocol projection.
        ValidatedExecutionConfiguration expected = new(
            profile switch
            {
                "fp32" => EducationalExecutionProfile.Fp32Diagnostic,
                "bf16" => EducationalExecutionProfile.Bfloat16Conformance,
                _ => throw new ArgumentOutOfRangeException(nameof(profile)),
            }
        );
        ExecutionConfiguration protocol = ExecutionConfigurationMapper.ToProtocol(expected);

        // When: The protocol configuration is mapped back to its typed value.
        ValidatedExecutionConfiguration observed = ExecutionConfigurationMapper.FromProtocol(protocol);

        // Then: Both mapping directions preserve the complete execution identity.
        Assert.Equal(expected, observed);
        Assert.Equal(protocol, ExecutionConfigurationMapper.ToProtocol(observed));
    }

    /// <summary>Verifies every wire field is authenticated before an internal value exists.</summary>
    /// <param name="field">The single field corrupted by the test.</param>
    [Theory]
    [InlineData("engine_id", Label = "engine_id")]
    [InlineData("backend_id", Label = "backend_id")]
    [InlineData("provider_id", Label = "provider_id")]
    [InlineData("configuration_id", Label = "configuration_id")]
    [InlineData("target_id", Label = "target_id")]
    [InlineData("device_id", Label = "device_id")]
    [InlineData("master_dtype", Label = "master_dtype")]
    [InlineData("compute_dtype", Label = "compute_dtype")]
    [InlineData("accumulation_dtype", Label = "accumulation_dtype")]
    [InlineData("storage_dtype", Label = "storage_dtype")]
    [InlineData("materialization_permission", Label = "materialization_permission")]
    public void ShouldRejectProtocolExecutionWhenAnyIdentityFieldIsUnsupported(string field)
    {
        // Given: A valid protocol configuration with one unsupported identity field.
        ExecutionConfiguration valid = ExecutionConfigurationMapper.ToProtocol(
            new ValidatedExecutionConfiguration(EducationalExecutionProfile.Fp32Diagnostic)
        );
        ExecutionConfiguration invalid = Mutate(valid, field);

        // When: The mapper attempts to admit the mutated protocol configuration.
        void Act()
        {
            ExecutionConfigurationMapper.FromProtocol(invalid);
        }

        // Then: Admission rejects the unsupported field.
        Assert.Throws<ArgumentException>(Act);
    }

    /// <summary>Verifies mismatch evidence retains a complete evaluated configuration row.</summary>
    [Fact]
    public void ShouldRetainEvaluatedIdentityWhenKnownProfileRequestIsInvalid()
    {
        // Given: A known profile request whose compute dtype mismatches its canonical row.
        ExecutionConfiguration canonical = ExecutionConfigurationMapper.ToProtocol(
            new ValidatedExecutionConfiguration(EducationalExecutionProfile.Fp32Diagnostic)
        );
        ExecutionConfiguration invalid = canonical with { ComputeDtype = "bf16" };

        // When: The mapper resolves the mismatched request.
        ExecutionConfigurationResolution resolution = ExecutionConfigurationMapper.Resolve(invalid);

        // Then: Resolution retains the evaluated canonical identity with an error.
        Assert.NotNull(resolution.Error);
        Assert.NotNull(resolution.EvaluatedExecution);
        Assert.Equal(canonical, ExecutionConfigurationMapper.ToProtocol(resolution.EvaluatedExecution));
    }

    /// <summary>Verifies no execution identity exists before a registered row is evaluated.</summary>
    [Fact]
    public void ShouldRetainNoEvaluatedIdentityWhenConfigurationProfileIsUnknown()
    {
        // Given: A request naming an unknown configuration profile.
        ExecutionConfiguration canonical = ExecutionConfigurationMapper.ToProtocol(
            new ValidatedExecutionConfiguration(EducationalExecutionProfile.Fp32Diagnostic)
        );
        ExecutionConfiguration invalid = canonical with { ConfigurationId = "unsupported" };

        // When: The mapper resolves the unknown profile request.
        ExecutionConfigurationResolution resolution = ExecutionConfigurationMapper.Resolve(invalid);

        // Then: Resolution returns an error without an evaluated execution identity.
        Assert.NotNull(resolution.Error);
        Assert.Null(resolution.EvaluatedExecution);
    }

    private static ExecutionConfiguration Mutate(ExecutionConfiguration valid, string field)
    {
        return field switch
        {
            "engine_id" => valid with { EngineId = "unsupported" },
            "backend_id" => valid with { BackendId = "unsupported" },
            "provider_id" => valid with { ProviderId = "unsupported" },
            "configuration_id" => valid with { ConfigurationId = "unsupported" },
            "target_id" => valid with { TargetId = "unsupported" },
            _ => MutateRouteDetail(valid, field),
        };
    }

    private static ExecutionConfiguration MutateRouteDetail(ExecutionConfiguration valid, string field)
    {
        return field switch
        {
            "device_id" => valid with { DeviceId = "unsupported" },
            "master_dtype" => valid with { MasterDtype = "unsupported" },
            "compute_dtype" => valid with { ComputeDtype = "unsupported" },
            "accumulation_dtype" => valid with { AccumulationDtype = "unsupported" },
            "storage_dtype" => valid with { StorageDtype = "unsupported" },
            "materialization_permission" => valid with { MaterializationPermission = "unsupported" },
            _ => throw new ArgumentOutOfRangeException(nameof(field)),
        };
    }
}
