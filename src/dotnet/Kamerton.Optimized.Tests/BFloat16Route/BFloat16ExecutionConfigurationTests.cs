using System;
using System.Runtime.Intrinsics;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Capability;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.Capability;
using Xunit;

namespace Kamerton.Optimized.Tests.BFloat16Route;

/// <summary>Exercises exact BF16 configuration admission and the real runner boundary.</summary>
public sealed class BFloat16ExecutionConfigurationTests
{
    /// <summary>Checks configuration authentication and request mapping use one execution identity.</summary>
    [Fact]
    public void ShouldPreserveBFloat16IdentityWhenConfigurationIsAuthenticatedAndMapped()
    {
        // Given: a complete BF16 model configuration with FP32 masters and accumulation.
        ConfigurationRecord record = BFloat16GraphTestContext.Configuration();
        byte[] bytes = ConfigurationCodec.Serialize(record);
        string digest = ConfigurationCodec.ComputeSha256(bytes);

        // When: the ordinary byte authenticator and runner mapper admit the configuration.
        AdmittedConfiguration admitted = AdmittedConfiguration.Admit(bytes, bytes.Length, digest);
        ExecutionConfiguration mapped = OptimizedExecutionConfigurationMapper.FromProtocol(
            admitted.ExecutionConfiguration
        );

        // Then: neither admission rewrites its bytes or substitutes the FP32 compute route.
        Assert.Equal(bytes, admitted.Serialize());
        Assert.Equal(digest, admitted.ConfigurationSha256);
        Assert.Equal(ExecutionConfigurations.BFloat16Route, mapped);
        Assert.Equal(mapped, OptimizedExecutionConfigurationMapper.ToProtocol(mapped));
        Assert.Equal("fp32", mapped.MasterDtype);
        Assert.Equal("fp32", mapped.AccumulationDtype);
        Assert.Equal("bf16", mapped.ComputeDtype);
        Assert.Equal("bf16", mapped.StorageDtype);
    }

    /// <summary>Checks a valid BF16 identity cannot hide any other execution tuple.</summary>
    [Theory]
    [InlineData("master", Label = "bf16_master_forbidden")]
    [InlineData("accumulation", Label = "bf16_accumulation_forbidden")]
    [InlineData("compute", Label = "fp32_compute_mismatch")]
    [InlineData("storage", Label = "fp32_storage_mismatch")]
    [InlineData("identity", Label = "fp32_identity_mismatch")]
    [InlineData("provider", Label = "provider_substitution")]
    public void ShouldRejectBFloat16RequestWhenExecutionFieldsContradictItsIdentity(string mutation)
    {
        // Given: a known BF16 identity with exactly one altered execution field.
        ExecutionConfiguration valid = ExecutionConfigurations.BFloat16Route;
        ExecutionConfiguration invalid = mutation switch
        {
            "master" => valid with { MasterDtype = "bf16" },
            "accumulation" => valid with { AccumulationDtype = "bf16" },
            "compute" => valid with { ComputeDtype = "fp32" },
            "storage" => valid with { StorageDtype = "fp32" },
            "identity" => valid with { ConfigurationId = ExecutionConfigurations.Float32Route.ConfigurationId },
            "provider" => valid with { ProviderId = "other_provider" },
            _ => throw new ArgumentOutOfRangeException(nameof(mutation)),
        };
        ConfigurationRecord record = BFloat16GraphTestContext.Configuration();
        ConfigurationCandidate candidate = new(
            ConfigurationRecord.ContractId,
            record.ModelConfiguration,
            record.WorkloadConfiguration,
            record.OptimizerConfiguration,
            invalid
        );

        // When: configuration and both request mapping directions validate the tuple.
        Assert.Throws<ConfigurationValidationException>(() => ConfigurationValidator.Validate(candidate));
        Assert.Throws<ArgumentException>(() => OptimizedExecutionConfigurationMapper.FromProtocol(invalid));

        // Then: even an alleged resolved route cannot bypass the same admission rule.
        Assert.Throws<ArgumentException>(() => OptimizedExecutionConfigurationMapper.ToProtocol(invalid));
    }

    /// <summary>Checks error-report resolution does not imply acceptance of the malformed request.</summary>
    [Fact]
    public void ShouldResolveBFloat16ReportIdentityWhenKnownRequestTupleIsInvalid()
    {
        // Given: a recognizable BF16 configuration whose provider was changed.
        ExecutionConfiguration invalid = ExecutionConfigurations.BFloat16Route with { ProviderId = "other" };

        // When: the runner resolves the identity for its usage-error report.
        bool recognized = OptimizedExecutionConfigurationMapper.TryResolve(
            invalid,
            out ExecutionConfiguration? resolved
        );

        // Then: it can report the actual supported tuple without admitting the caller's tuple.
        Assert.True(recognized);
        Assert.Equal(ExecutionConfigurations.BFloat16Route, resolved);
        Assert.Throws<ArgumentException>(() => OptimizedExecutionConfigurationMapper.FromProtocol(invalid));
        Assert.False(
            OptimizedExecutionConfigurationMapper.TryResolve(invalid with { ConfigurationId = "unregistered" }, out _)
        );
    }

    /// <summary>Checks the BF16 graph's register route is not misreported as native BF16 instructions.</summary>
    [Fact]
    public void ShouldReportFp32RegisterArithmeticWhenBFloat16StorageRouteIsQueried()
    {
        // Given: ordinary validated BF16 graph configuration.
        ConfigurationRecord record = BFloat16GraphTestContext.Configuration();

        // When: both graph and runner capability entry points inspect the route.
        OptimizedCapabilitySnapshot graph = OptimizedCapabilities.QueryCapabilities(record);
        OptimizedCapabilitySnapshot runner = OptimizedCapabilities.QueryCapabilities(record.ExecutionConfiguration);

        // Then: typed BF16 stores bind the actual FP32 vector mechanism without claiming matrix cores.
        Assert.NotNull(graph.ResolvedKernelRoute);
        Assert.Equal(graph.ResolvedKernelRoute, runner.ResolvedKernelRoute);
        Assert.EndsWith(":bf16_stores", graph.ResolvedKernelRoute.ResolvedRouteIdentity, StringComparison.Ordinal);
        Assert.Contains(
            Vector512.IsHardwareAccelerated
                ? "system_runtime_intrinsics_vector512_fp32"
                : "system_numerics_vector_fp32",
            graph.ResolvedKernelRoute.ResolvedRouteIdentity,
            StringComparison.Ordinal
        );
        Assert.All(graph.DtypeCapabilities, row => Assert.True(row.NativeMatrixCoreOnThisDevice.IsNotClaimed));
    }

    /// <summary>Checks the public host accepts BF16 selection while retaining truthful capability evidence.</summary>
    [Fact]
    public void ShouldPublishBFloat16RequestIdentityWhenRealHostQueriesCapabilities()
    {
        // Given: the ordinary capability request selecting only the exact BF16 execution tuple.
        string request = OptimizedRunnerTestContext
            .CapabilitiesRequestJson.Replace("_fp32", "_bf16", StringComparison.Ordinal)
            .Replace("\"compute_dtype\":\"fp32\"", "\"compute_dtype\":\"bf16\"", StringComparison.Ordinal)
            .Replace("\"storage_dtype\":\"fp32\"", "\"storage_dtype\":\"bf16\"", StringComparison.Ordinal);

        // When: the actual public runner validates, executes, and publishes its capability request.
        using OptimizedCapabilityRun run = OptimizedCapabilityRun.InProcess(request);
        using JsonDocument report = run.ReadReport();

        // Then: the report retains the requested BF16 route and publishes one authenticated evidence artifact.
        Assert.Equal(ProtocolConstants.SuccessExitCode, run.ExitCode);
        JsonElement execution = report.RootElement.GetProperty("resolved_execution");
        Assert.Equal("bf16", execution.GetProperty("compute_dtype").GetString());
        Assert.Equal("bf16", execution.GetProperty("storage_dtype").GetString());
        Assert.Equal("fp32", execution.GetProperty("master_dtype").GetString());
        Assert.Single(report.RootElement.GetProperty("outputs").EnumerateArray());
        Assert.NotEmpty(run.ReadEvidence());
    }
}
