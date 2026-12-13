using System;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Xunit;

namespace Kamerton.Optimized.Tests.Configuration;

/// <summary>Verifies the optimized .NET semantic configuration boundary.</summary>
public sealed class ConfigurationValidatorTests
{
    /// <summary>Verifies graph-only configurations exclude optimizer configuration.</summary>
    [Fact]
    public void ShouldAdmitAbsentOptimizerWhenConfigurationIsGraphOnly()
    {
        // Given: a complete graph-only configuration candidate.
        ConfigurationCandidate candidate = CreateCandidate(optimizerConfiguration: null);

        // When: semantic configuration validation runs.
        ConfigurationRecord admitted = ConfigurationValidator.Validate(candidate);

        // Then: the immutable result preserves the closed graph-only branch.
        Assert.Null(admitted.WorkloadConfiguration);
        Assert.Null(admitted.OptimizerConfiguration);
        Assert.Same(candidate.ModelConfiguration, admitted.ModelConfiguration);
        Assert.Same(candidate.ExecutionConfiguration, admitted.ExecutionConfiguration);
    }

    /// <summary>Verifies training configurations include optimizer configuration.</summary>
    [Fact]
    public void ShouldAdmitPresentOptimizerWhenConfigurationIsTraining()
    {
        // Given: a complete training configuration candidate.
        OptimizerConfiguration optimizerConfiguration = CreateOptimizer();
        ConfigurationCandidate candidate = CreateCandidate(optimizerConfiguration);

        // When: semantic configuration validation runs.
        ConfigurationRecord admitted = ConfigurationValidator.Validate(candidate);

        // Then: the immutable result preserves the closed training branch.
        Assert.Null(admitted.WorkloadConfiguration);
        Assert.Same(optimizerConfiguration, admitted.OptimizerConfiguration);
    }

    /// <summary>Verifies workload and optimizer presence are independent optional branches.</summary>
    [Theory]
    [InlineData(false, false, Label = "model-only")]
    [InlineData(false, true, Label = "optimizer-without-batch")]
    [InlineData(true, false, Label = "workload-without-optimizer")]
    [InlineData(true, true, Label = "training-workload")]
    public void ShouldAdmitIndependentBranchesWhenWorkloadAndOptimizerPresenceVary(
        bool includeWorkload,
        bool includeOptimizer
    )
    {
        // Given: A complete record with independently selected workload and optimizer branches.
        WorkloadConfiguration? workload = includeWorkload ? new(8, LossIdentity.MeanSquaredError) : null;
        ConfigurationCandidate candidate = CreateCandidate(includeOptimizer ? CreateOptimizer() : null) with
        {
            WorkloadConfiguration = workload,
        };

        // When: Typed admission captures the exact record.
        ConfigurationRecord admitted = ConfigurationValidator.Validate(candidate);

        // Then: No branch discriminator, default batch or invented optimizer is introduced.
        Assert.Same(workload, admitted.WorkloadConfiguration);
        Assert.Same(candidate.OptimizerConfiguration, admitted.OptimizerConfiguration);
    }

    /// <summary>Verifies complete contract identity dispatch precedes admission.</summary>
    [Fact]
    public void ShouldRejectUnknownContractIdentityWhenValidating()
    {
        // Given: a candidate for an unknown configuration contract.
        ConfigurationCandidate candidate = CreateCandidate(optimizerConfiguration: null) with
        {
            ContractId = "kamerton:configuration:2.0",
        };

        // When: semantic configuration validation runs.
        void Act()
        {
            ConfigurationValidator.Validate(candidate);
        }

        // Then: family fields are not admitted under the wrong version.
        Assert.Throws<ConfigurationValidationException>(Act);
    }

    /// <summary>Verifies every execution field belongs to the registered optimized route.</summary>
    [Theory]
    [InlineData("engine_id", "other_engine", "device_id", "other_device", Label = "engine_and_device")]
    [InlineData("backend_id", "other_backend", "master_dtype", "bf16", Label = "backend_and_master_dtype")]
    [InlineData("provider_id", "other_provider", "compute_dtype", "bf16", Label = "provider_and_compute_dtype")]
    [InlineData(
        "configuration_id",
        "other_configuration",
        "accumulation_dtype",
        "bf16",
        Label = "configuration_and_accumulation_dtype"
    )]
    [InlineData("target_id", "gpu", "storage_dtype", "bf16", Label = "target_and_storage_dtype")]
    [InlineData(
        "device_id",
        "other_device",
        "materialization_permission",
        "allow",
        Label = "device_and_materialization"
    )]
    public void ShouldRejectUnregisteredExecutionValuesWhenValidating(
        string firstField,
        string firstValue,
        string secondField,
        string secondValue
    )
    {
        // Given: two independently unregistered fields from one execution-field pair.
        ConfigurationCandidate valid = CreateCandidate(optimizerConfiguration: null);

        // When: each otherwise-valid candidate is checked independently.
        ConfigurationCandidate[] invalidCandidates =
        [
            valid with
            {
                ExecutionConfiguration = Mutate(valid.ExecutionConfiguration, firstField, firstValue),
            },
            valid with
            {
                ExecutionConfiguration = Mutate(valid.ExecutionConfiguration, secondField, secondValue),
            },
        ];

        // Then: neither unregistered execution value is admitted.
        foreach (ConfigurationCandidate invalid in invalidCandidates)
        {
            Assert.Throws<ConfigurationValidationException>(() => ConfigurationValidator.Validate(invalid));
        }
    }

    /// <summary>Verifies compute and storage dtypes select one coherent route.</summary>
    [Fact]
    public void ShouldRejectMismatchedComputeAndStorageDtypesWhenValidating()
    {
        // Given: individually valid dtype identifiers from different dtype routes.
        ConfigurationCandidate valid = CreateCandidate(optimizerConfiguration: null);
        ConfigurationCandidate invalid = valid with
        {
            ExecutionConfiguration = valid.ExecutionConfiguration with { StorageDtype = "bf16" },
        };

        // When: semantic configuration validation runs.
        void Act()
        {
            ConfigurationValidator.Validate(invalid);
        }

        // Then: the unsupported cross-field combination is refused.
        Assert.Throws<ConfigurationValidationException>(Act);
    }

    private static ConfigurationCandidate CreateCandidate(OptimizerConfiguration? optimizerConfiguration)
    {
        return new ConfigurationCandidate(
            ConfigurationRecord.ContractId,
            new ModelConfiguration(
                inputWidth: 8,
                modelWidth: 32,
                intermediateWidth: 64,
                blockCount: 2,
                outputWidth: 4,
                outputBias: false,
                rmsEpsilon: 1e-6
            ),
            null,
            optimizerConfiguration,
            new ExecutionConfiguration(
                "dotnet_optimized",
                "cpu_simd",
                "project_owned_simd",
                "dotnet_optimized_cpu_simd_fp32",
                "cpu",
                "host_cpu",
                "fp32",
                "fp32",
                "fp32",
                "fp32",
                "forbid"
            )
        );
    }

    private static OptimizerConfiguration CreateOptimizer()
    {
        return new OptimizerConfiguration(
            OptimizerVariant.AdamW32,
            learningRate: 0.001,
            betaOne: 0.9,
            betaTwo: 0.95,
            optimizerEpsilon: 1e-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );
    }

    private static ExecutionConfiguration Mutate(ExecutionConfiguration valid, string field, string value)
    {
        return field switch
        {
            "master_dtype" => valid with { MasterDtype = value },
            "compute_dtype" => valid with { ComputeDtype = value },
            "accumulation_dtype" => valid with { AccumulationDtype = value },
            "storage_dtype" => valid with { StorageDtype = value },
            _ => MutateIdentity(valid, field, value),
        };
    }

    private static ExecutionConfiguration MutateIdentity(ExecutionConfiguration valid, string field, string value)
    {
        return field switch
        {
            "engine_id" => valid with { EngineId = value },
            "backend_id" => valid with { BackendId = value },
            "provider_id" => valid with { ProviderId = value },
            "configuration_id" => valid with { ConfigurationId = value },
            "target_id" => valid with { TargetId = value },
            "device_id" => valid with { DeviceId = value },
            "materialization_permission" => valid with { MaterializationPermission = value },
            _ => throw new ArgumentOutOfRangeException(nameof(field)),
        };
    }
}
