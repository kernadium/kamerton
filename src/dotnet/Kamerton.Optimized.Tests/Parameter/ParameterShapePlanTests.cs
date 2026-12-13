using System;
using System.Globalization;
using System.Linq;
using Kamerton.Contracts.V1.Configuration;
using Xunit;

namespace Kamerton.Optimized.Tests.Parameter;

/// <summary>Verifies dotnet_optimized's constant-memory parameter-shape planning operation.</summary>
public sealed class ParameterShapePlanTests
{
    /// <summary>Verifies complete canonical inventory order and shape metadata.</summary>
    [Fact]
    public void ShouldExposeCompleteInventoryWhenOutputBiasIsEnabled()
    {
        // Given: a two-block configuration with its conditional output bias enabled.
        ModelConfiguration configuration = CreateConfiguration(blockCount: 2, outputBias: true);

        // When: the parameter-shape planning operation creates a lazy plan.
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration);

        // Then: every canonical parameter appears once in exact graph order.
        Assert.Equal(12, plan.Count);
        Assert.Equal(
            [
                "input_projection.weight",
                "blocks.00000000.normalization_scale",
                "blocks.00000000.up_projection.weight",
                "blocks.00000000.gate_projection.weight",
                "blocks.00000000.down_projection.weight",
                "blocks.00000001.normalization_scale",
                "blocks.00000001.up_projection.weight",
                "blocks.00000001.gate_projection.weight",
                "blocks.00000001.down_projection.weight",
                "final_normalization.normalization_scale",
                "output_projection.weight",
                "output_projection.bias",
            ],
            plan.Select(descriptor => descriptor.Name.CanonicalName)
        );
        Assert.Equal([32UL, 8UL], plan[0].Shape.Dimensions.ToArray());
        Assert.Equal([64UL, 32UL], plan[2].Shape.Dimensions.ToArray());
        Assert.Equal([32UL, 64UL], plan[4].Shape.Dimensions.ToArray());
        Assert.Equal(ParameterKind.Bias, plan[^1].Kind);
    }

    /// <summary>Verifies the conditional bias is the only omitted descriptor.</summary>
    [Fact]
    public void ShouldOmitOnlyOutputBiasWhenOutputBiasIsDisabled()
    {
        // Given: equivalent two-block configurations with and without output bias.
        ParameterShapePlan biased = ParameterShapePlan.Create(CreateConfiguration(blockCount: 2, outputBias: true));
        ParameterShapePlan biasless = ParameterShapePlan.Create(CreateConfiguration(blockCount: 2, outputBias: false));

        // When: shared descriptor names are enumerated.
        string[] observed = [.. biasless.Select(descriptor => descriptor.Name.CanonicalName)];

        // Then: all shared entries preserve order and only output bias is absent.
        Assert.Equal(11, biasless.Count);
        Assert.Equal(biased.Take(biased.Count - 1).Select(descriptor => descriptor.Name.CanonicalName), observed);
        Assert.DoesNotContain("output_projection.bias", observed);
    }

    /// <summary>Verifies maximum block counts remain addressable without eager allocation.</summary>
    [Fact]
    public void ShouldRetainConstantMemoryWhenMaximumBlockCountIsPlanned()
    {
        // Given: the largest legal block count with unit-width inventory arithmetic.
        ModelConfiguration configuration = CreateConfiguration(
            ModelConfiguration.MaximumBlockCount,
            outputBias: true,
            modelWidth: 1,
            intermediateWidth: 1
        );

        // When: terminal descriptors are accessed directly without enumeration.
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration);
        ParameterShapeDescriptor lastBlock = plan[400_000_000];
        ParameterShapeDescriptor last = plan[^1];

        // Then: count and terminal names resolve without materializing the inventory.
        Assert.Equal(400_000_004, plan.Count);
        Assert.Equal("blocks.99999999.down_projection.weight", lastBlock.Name.CanonicalName);
        Assert.Equal("output_projection.bias", last.Name.CanonicalName);
    }

    /// <summary>Verifies block ordinals are culture-independent ASCII wire stems.</summary>
    [Fact]
    public void ShouldRenderAsciiOrdinalWhenCurrentCultureUsesOtherDigits()
    {
        // Given: an Arabic host culture and a multi-block shape plan.
        CultureInfo previous = CultureInfo.CurrentCulture;
        CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo("ar-EG");

        try
        {
            // When: an interior block descriptor is addressed.
            ParameterShapeDescriptor descriptor = ParameterShapePlan.Create(
                CreateConfiguration(blockCount: 13, outputBias: false)
            )[49];

            // Then: invariant eight-digit ASCII spelling remains canonical.
            Assert.Equal("blocks.00000012.normalization_scale", descriptor.Name.CanonicalName);
        }
        finally
        {
            CultureInfo.CurrentCulture = previous;
        }
    }

    /// <summary>Verifies no index outside the complete inventory is accepted.</summary>
    [Theory]
    [InlineData(-1, Label = "below-inventory")]
    [InlineData(11, Label = "at-inventory-end")]
    public void ShouldRejectIndexWhenOutsideInventory(int index)
    {
        // Given: a biasless two-block plan containing exactly eleven descriptors.
        ParameterShapePlan plan = ParameterShapePlan.Create(CreateConfiguration(blockCount: 2, outputBias: false));

        // When: an out-of-range descriptor is requested.
        void Act()
        {
            _ = plan[index];
        }

        // Then: indexed access rejects the invalid coordinate.
        Assert.Throws<ArgumentOutOfRangeException>(Act);
    }

    private static ModelConfiguration CreateConfiguration(
        int blockCount,
        bool outputBias,
        int modelWidth = 32,
        int intermediateWidth = 64
    )
    {
        return new ModelConfiguration(
            inputWidth: 8,
            modelWidth,
            intermediateWidth,
            blockCount,
            outputWidth: 4,
            outputBias,
            rmsEpsilon: 1e-6
        );
    }
}
