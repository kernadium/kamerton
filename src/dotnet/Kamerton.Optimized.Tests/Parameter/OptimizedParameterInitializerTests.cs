using System;
using System.Linq;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Parameter;
using Kamerton.Optimized.Tests.Executions;
using Kamerton.RandomNumberGeneration;
using Kamerton.TestSupport.Parameter;
using Xunit;

namespace Kamerton.Optimized.Tests.Parameter;

/// <summary>Verifies dotnet_optimized-owned PRNG addressing and complete parameter publication.</summary>
public sealed class OptimizedParameterInitializerTests
{
    /// <summary>Verifies canonical graph order becomes the frozen random-matrix ordinal.</summary>
    [Theory]
    [InlineData("input_projection.weight", 0UL, Label = "input-projection")]
    [InlineData("blocks.00000000.up_projection.weight", 1UL, Label = "block-up")]
    [InlineData("blocks.00000000.gate_projection.weight", 2UL, Label = "block-gate")]
    [InlineData("blocks.00000000.down_projection.weight", 3UL, Label = "block-down")]
    [InlineData("output_projection.weight", 4UL, Label = "output-projection")]
    public void ShouldMapCanonicalOrdinalWhenMatrixAddressIsResolved(string parameterName, ulong expectedOrdinal)
    {
        // Given: the canonical tiny GRAPH-001 parameter plan.
        ConfigurationRecord configuration = TinyConfiguration(outputBias: true);
        ParameterShapeDescriptor descriptor = ParameterShapePlan
            .Create(configuration.ModelConfiguration)
            .Single(candidate => candidate.Name.CanonicalName == parameterName);

        // When: dotnet_optimized resolves the matrix's PRNG-001 address.
        ulong observed = ParameterInitializationAddress.GetRandomMatrixOrdinal(
            configuration.ModelConfiguration,
            descriptor
        );

        // Then: the ordinal equals matrix-only canonical order.
        Assert.Equal(expectedOrdinal, observed);
    }

    /// <summary>Verifies complete deterministic bytes, constants, order, and generation identity.</summary>
    [Fact]
    public void ShouldPublishPinnedRegistryWhenEngineInitializeCompletes()
    {
        // Given: a tiny biased dotnet_optimized configuration and deterministic normal math.
        ConfigurationRecord configuration = TinyConfiguration(outputBias: true);
        UnitMultiplierNormalMath normalMath = new();

        // When: the registered engine.initialize operation materializes a complete generation.
        OptimizedParameterRegistry registry = RegisteredEngineOperations.Initialize(
            new EngineInitializeRequest(
                configuration,
                OptimizedExecutionTestContext.InitializationInput(0UL),
                normalMath
            )
        );

        // Then: canonical order, exact bits, constants, and generation identity are pinned.
        TinyParameterInitializationAssertions.AssertPinnedUnitMultiplierRegistry(
            registry.Select(entry => entry.Name.CanonicalName),
            name => Bits(registry, name),
            registry.ParameterGenerationId.Value,
            normalMath.OperationCount
        );
    }

    /// <summary>Verifies dotnet_optimized initialization consumes the shared strict scalar implementation.</summary>
    [Fact]
    public void ShouldMatchCanonicalGenerationWhenSharedNormalMathIsUsed()
    {
        // Given: the shared correctly-rounded provider identified by the frozen witness revision.
        ConfigurationRecord configuration = TinyConfiguration(outputBias: true);
        CorrectlyRoundedBinary32NormalMath normalMath = CorrectlyRoundedBinary32NormalMath.Create(
            "strict_scalar_semantics_battery_v1"
        );

        // When: dotnet_optimized initializes the complete tiny parameter generation.
        OptimizedParameterRegistry registry = RegisteredEngineOperations.Initialize(
            new EngineInitializeRequest(
                configuration,
                OptimizedExecutionTestContext.InitializationInput(0UL),
                normalMath
            )
        );

        // Then: matrix bytes and the generation identity match the canonical dotnet_educational generation.
        TinyParameterInitializationAssertions.AssertPinnedCanonicalProviderRegistry(
            name => Bits(registry, name),
            registry.ParameterGenerationId.Value
        );
    }

    /// <summary>Verifies a failed normal provider cannot publish a partial registry.</summary>
    [Fact]
    public void ShouldReturnNoRegistryWhenNormalProviderFailsDuringInitialization()
    {
        // Given: a provider that fails after earlier matrix elements have been materialized locally.
        ConfigurationRecord configuration = TinyConfiguration(outputBias: true);
        InvalidOperationException expected = new("injected normal-math failure");
        UnitMultiplierNormalMath normalMath = new(expected);
        OptimizedParameterRegistry? published = null;

        // When: engine.initialize reaches the injected provider failure.
        InvalidOperationException observed = Assert.Throws<InvalidOperationException>(() =>
            published = RegisteredEngineOperations.Initialize(
                new EngineInitializeRequest(
                    configuration,
                    OptimizedExecutionTestContext.InitializationInput(0UL),
                    normalMath
                )
            )
        );

        // Then: the exact failure escapes and no registry value was returned or published.
        Assert.Same(expected, observed);
        Assert.Null(published);
        Assert.Equal(3, normalMath.LogCallCount);
    }

    private static ConfigurationRecord TinyConfiguration(bool outputBias)
    {
        ModelConfiguration model = TinyParameterInitializationAssertions.TinyModel(outputBias);
        ExecutionConfiguration execution = new(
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
        );
        return ConfigurationValidator.Validate(
            new ConfigurationCandidate(
                ConfigurationRecord.ContractId,
                model,
                null,
                OptimizerConfiguration: null,
                execution
            )
        );
    }

    private static uint[] Bits(OptimizedParameterRegistry registry, string parameterName)
    {
        float[] values = registry
            .Single(entry => entry.Name.CanonicalName == parameterName)
            .Tensor.BindDirectBinary32(parameterName)
            .Values.ToArray();
        return [.. values.Select(BitConverter.SingleToUInt32Bits)];
    }
}
