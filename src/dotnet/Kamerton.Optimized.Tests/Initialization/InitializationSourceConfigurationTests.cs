using System;
using System.Collections.ObjectModel;
using System.IO;
using System.Security.Cryptography;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Runner.Artifact;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Runner.Initialization;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.Optimized.Tests.Kernels;
using Kamerton.Optimized.Tests.Optimizer;
using Kamerton.RandomNumberGeneration;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Initialization;
using Kamerton.RunnerSupport.InMemory;
using Xunit;

namespace Kamerton.Optimized.Tests.Initialization;

/// <summary>Proves authenticated reference metadata is independent of dotnet_optimized runtime selection.</summary>
public sealed class InitializationSourceConfigurationTests
{
    /// <summary>Ordinary initialization admits a concrete executable configuration and source-owned seed.</summary>
    [Theory]
    [InlineData(false, Label = "adamw32")]
    [InlineData(true, Label = "hybrid")]
    public void ShouldPreserveExactSourceIdentityWhenOrdinaryInitializationIsPrepared(bool hybrid)
    {
        // Given: A concrete configuration and authenticated ordinary seed, without any golden manifest.
        ConfigurationRecord source = ConfigurationRecord.Create(
            OptimizedExecutionTestContext.Model(),
            null,
            hybrid ? OptimizerFacadeTestContext.HybridOptimizer() : OptimizerFacadeTestContext.Optimizer(),
            ExecutionConfigurations.Float32Route
        );
        byte[] configurationBytes = ConfigurationCodec.Serialize(source);
        byte[] seed = "{\"parameter_seed\":\"0x0000000000000456\"}"u8.ToArray();
        ArtifactReference input = new(
            "initialization_input",
            ProtocolConstants.ContractId,
            "application/json",
            "input.json",
            seed.Length.ToString(System.Globalization.CultureInfo.InvariantCulture),
            Convert.ToHexStringLower(SHA256.HashData(seed))
        );
        using JsonDocument configuration = JsonDocument.Parse(configurationBytes);
        InitializationAuthority authority = InitializationAuthority.Admit(configuration.RootElement, seed, input);
        string directory = OptimizedRunnerTestContext.CreateDirectory();
        try
        {
            string outputDirectory = Path.Combine(directory, "outputs");
            Directory.CreateDirectory(outputDirectory);
            ArtifactPublicationPlan plan = new(
                outputDirectory,
                Path.Combine(outputDirectory, "report.json"),
                Targets(outputDirectory)
            );
            InMemoryStagedArtifactStore store = new(16 * 1024 * 1024);
            using ArtifactPublicationTransaction transaction = new(plan, store);
            CorrectlyRoundedBinary32NormalMath provider = CorrectlyRoundedBinary32NormalMath.Create(
                "strict_scalar_semantics_battery_v1"
            );

            // When: dotnet_optimized prepares its complete ordinary parameter, state, record, ledger and descriptor
            // outputs.
            ReadOnlyCollection<ArtifactReference> outputs = InitializationArtifacts.Prepare(
                authority,
                provider,
                transaction
            );

            // Then: Configuration/seed provenance is unchanged and no staged member is published early.
            Assert.Equal(configurationBytes, ConfigurationCodec.Serialize(authority.Configuration));
            Assert.Equal(0x456UL, authority.InitializationInput.ParameterSeed);
            Assert.Equal(5, outputs.Count);
            foreach (ArtifactReference output in outputs)
            {
                Assert.False(store.ContainsPublished(Path.Combine(outputDirectory, output.Name)));
            }
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    /// <summary>
    /// Checks source-only admission still rejects malformed identities and unsupported numeric metadata.
    /// </summary>
    [Theory]
    [InlineData("identity", "Uppercase", Label = "uppercase-identity")]
    [InlineData("identity", "invalid..value", Label = "adjacent-separators")]
    [InlineData("identity", "invalid-", Label = "trailing-separator")]
    [InlineData("identity", "invalid/value", Label = "path-not-identifier")]
    [InlineData("identity", "", Label = "empty-identity")]
    [InlineData("master", "bf16", Label = "non-fp32-master")]
    [InlineData("compute", "fp64", Label = "fp64-compute")]
    [InlineData("storage", "fp64", Label = "fp64-storage")]
    [InlineData("accumulation", "bf16", Label = "bf16-accumulation")]
    public void ShouldRejectSourceMetadataWhenExecutionIdentityIsInvalid(string field, string value)
    {
        // Given: a source execution identity with exactly one malformed field.
        ExecutionConfiguration valid = OptimizedKernelTestContext.Execution();
        ExecutionConfiguration invalid = field switch
        {
            "identity" => valid with { EngineId = value },
            "master" => valid with { MasterDtype = value },
            "compute" => valid with { ComputeDtype = value },
            "storage" => valid with { StorageDtype = value },
            "accumulation" => valid with { AccumulationDtype = value },
            _ => throw new ArgumentOutOfRangeException(nameof(field)),
        };

        // When: the engine validates non-executable source metadata.
        Assert.Throws<ConfigurationValidationException>(() => InitializationSourceExecution.Validate(invalid));

        // Then: source admission did not broaden executable-route admission either.
        Assert.Throws<ArgumentException>(() => OptimizedExecutionConfigurationMapper.FromProtocol(invalid));
    }

    /// <summary>Proves metadata support for refused diagnostic tokens cannot activate fp16 execution.</summary>
    [Fact]
    public void ShouldRefuseExecutionWhenFp16AppearsOnlyAsSourceMetadata()
    {
        // Given: a structurally valid source identity carrying the retained fp16 diagnostic token.
        ExecutionConfiguration source = OptimizedKernelTestContext.Execution() with
        {
            ComputeDtype = "fp16",
            StorageDtype = "fp16",
        };

        // When: source metadata is parsed independently of the executable catalog.
        InitializationSourceExecution.Validate(source);

        // Then: the same values remain forbidden as an dotnet_optimized execution request.
        Assert.Throws<TrainingRecipeDtypeException>(() => OptimizedExecutionConfigurationMapper.FromProtocol(source));
    }

    private static ArtifactPublicationTarget[] Targets(string outputDirectory)
    {
        ArtifactPublicationTarget[] targets = new ArtifactPublicationTarget[
            InitializationRequestContract.OutputNames(true).Length
        ];
        for (int index = 0; index < targets.Length; index++)
        {
            string name = InitializationRequestContract.OutputNames(true)[index];
            OutputDeclaration declaration = new(
                name,
                index < 2 ? "kamerton:tensorpack:1.0"
                    : name == "initialization_record" ? "kamerton:initialization:1.0"
                    : "kamerton:optimizer_state:1.0",
                index < 2 ? "application/vnd.kamerton.tensorpack.v1" : "application/json",
                $"outputs/{name}"
            );
            targets[index] = new ArtifactPublicationTarget(declaration, Path.Combine(outputDirectory, name));
        }

        return targets;
    }
}
