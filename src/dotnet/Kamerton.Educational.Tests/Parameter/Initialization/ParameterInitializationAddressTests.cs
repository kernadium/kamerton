using System;
using System.Linq;
using Kamerton.Contracts.V1.Configuration;
using Xunit;

namespace Kamerton.Educational.Tests.Parameter.Initialization;

/// <summary>Verifies PRNG-001 ordinal assignment over authenticated GRAPH-001 descriptors.</summary>
public sealed class WhenAParameterInitializationAddressIsDerived
{
    /// <summary>Verifies every random role receives the frozen ordinal at two blocks.</summary>
    [Theory]
    [InlineData("input_projection.weight", 0UL, Label = "input")]
    [InlineData("blocks.00000000.up_projection.weight", 1UL, Label = "block-zero-up")]
    [InlineData("blocks.00000000.gate_projection.weight", 2UL, Label = "block-zero-gate")]
    [InlineData("blocks.00000000.down_projection.weight", 3UL, Label = "block-zero-down")]
    [InlineData("blocks.00000001.up_projection.weight", 4UL, Label = "block-one-up")]
    [InlineData("blocks.00000001.gate_projection.weight", 5UL, Label = "block-one-gate")]
    [InlineData("blocks.00000001.down_projection.weight", 6UL, Label = "block-one-down")]
    [InlineData("output_projection.weight", 7UL, Label = "output")]
    public void ShouldReturnFrozenOrdinalWhenDescriptorNamesRandomMatrix(string name, ulong expectedOrdinal)
    {
        // Given: a two-block plan descriptor for the requested random matrix.
        ModelConfiguration configuration = Configuration(blockCount: 2, outputBias: true);
        ParameterShapeDescriptor descriptor = ParameterShapePlan
            .Create(configuration)
            .Single(entry => entry.Name.CanonicalName == name);

        // When: the descriptor's initialization ordinal is resolved.
        ulong ordinal = ParameterInitializationAddress.GetRandomMatrixOrdinal(configuration, descriptor);

        // Then: the ordinal matches the frozen PRNG-001 assignment.
        Assert.Equal(expectedOrdinal, ordinal);
    }

    /// <summary>Verifies the largest graph reaches the exact final two PRNG ordinals.</summary>
    [Fact]
    public void ShouldReturnMaximumOrdinalsWhenLastBlockAndOutputAreAddressed()
    {
        // Given: the largest valid graph and its final block and output descriptors.
        ModelConfiguration configuration = Configuration(
            blockCount: 100_000_000,
            outputBias: false,
            modelWidth: 1,
            intermediateWidth: 1
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration);

        // When: both terminal initialization ordinals are resolved.
        ulong lastDown = ParameterInitializationAddress.GetRandomMatrixOrdinal(configuration, plan[400_000_000]);
        ulong output = ParameterInitializationAddress.GetRandomMatrixOrdinal(configuration, plan[400_000_002]);

        // Then: the ordinals reach the exact upper GRAPH-001 addresses.
        Assert.Equal(300_000_000UL, lastDown);
        Assert.Equal(300_000_001UL, output);
    }

    /// <summary>Verifies deterministic parameters never consume random matrix addresses.</summary>
    [Theory]
    [InlineData("blocks.00000000.normalization_scale", Label = "block-scale")]
    [InlineData("final_normalization.normalization_scale", Label = "final-scale")]
    [InlineData("output_projection.bias", Label = "output-bias")]
    public void ShouldRefuseAddressWhenParameterIsDeterministic(string name)
    {
        // Given: a deterministic parameter descriptor from an authenticated plan.
        ModelConfiguration configuration = Configuration(blockCount: 1, outputBias: true);
        ParameterShapeDescriptor descriptor = ParameterShapePlan
            .Create(configuration)
            .Single(entry => entry.Name.CanonicalName == name);

        // When: a random-matrix initialization ordinal is requested for it.
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() =>
            ParameterInitializationAddress.GetRandomMatrixOrdinal(configuration, descriptor)
        );

        // Then: the address resolver identifies the descriptor as non-random.
        Assert.Contains("not a random GRAPH-001 matrix", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies caller-carried classification cannot override the configuration plan.</summary>
    [Fact]
    public void ShouldRejectDescriptorWhenShapeComesFromDifferentConfiguration()
    {
        // Given: a target configuration and a same-role descriptor with foreign dimensions.
        ModelConfiguration configuration = Configuration(
            blockCount: 1,
            outputBias: false,
            modelWidth: 5,
            intermediateWidth: 7
        );
        ModelConfiguration foreignConfiguration = Configuration(
            blockCount: 1,
            outputBias: false,
            modelWidth: 13,
            intermediateWidth: 17
        );
        ParameterShapeDescriptor foreignDescriptor = ParameterShapePlan.Create(foreignConfiguration)[2];

        // When: the foreign descriptor is resolved against the target configuration.
        ModelConfigurationException error = Assert.Throws<ModelConfigurationException>(() =>
            ParameterInitializationAddress.GetRandomMatrixOrdinal(configuration, foreignDescriptor)
        );

        // Then: configuration ownership validation rejects the descriptor.
        Assert.Equal("descriptor", error.ParamName);
        Assert.Contains("configuration-owned", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies a valid foreign block descriptor cannot address past the target graph.</summary>
    [Fact]
    public void ShouldRejectDescriptorWhenBlockOrdinalIsOutsideTargetConfiguration()
    {
        // Given: a second-block descriptor and a target configuration with only one block.
        ModelConfiguration target = Configuration(blockCount: 1, outputBias: false);
        ModelConfiguration foreign = Configuration(blockCount: 2, outputBias: false);
        ParameterShapeDescriptor foreignSecondBlockUp = ParameterShapePlan.Create(foreign)[6];

        // When: the out-of-range block descriptor is resolved against the target.
        ModelConfigurationException error = Assert.Throws<ModelConfigurationException>(() =>
            ParameterInitializationAddress.GetRandomMatrixOrdinal(target, foreignSecondBlockUp)
        );

        // Then: configuration ownership validation rejects the descriptor.
        Assert.Equal("descriptor", error.ParamName);
        Assert.Contains("configuration-owned", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies a conditional descriptor is rejected when its route is disabled.</summary>
    [Fact]
    public void ShouldRejectDescriptorWhenOutputBiasRouteIsDisabled()
    {
        // Given: an output-bias descriptor and a target configuration with bias disabled.
        ModelConfiguration withoutBias = Configuration(blockCount: 1, outputBias: false);
        ModelConfiguration withBias = Configuration(blockCount: 1, outputBias: true);
        ParameterShapeDescriptor biasDescriptor = ParameterShapePlan.Create(withBias)[7];

        // When: the conditional descriptor is resolved against the disabled route.
        ModelConfigurationException error = Assert.Throws<ModelConfigurationException>(() =>
            ParameterInitializationAddress.GetRandomMatrixOrdinal(withoutBias, biasDescriptor)
        );

        // Then: descriptor validation reports the rejected descriptor parameter.
        Assert.Equal("descriptor", error.ParamName);
    }

    private static ModelConfiguration Configuration(
        int blockCount,
        bool outputBias,
        int modelWidth = 5,
        int intermediateWidth = 7
    )
    {
        return new ModelConfiguration(
            inputWidth: 3,
            modelWidth: modelWidth,
            intermediateWidth: intermediateWidth,
            blockCount: blockCount,
            outputWidth: 11,
            outputBias: outputBias,
            rmsEpsilon: 1.0E-6
        );
    }
}
