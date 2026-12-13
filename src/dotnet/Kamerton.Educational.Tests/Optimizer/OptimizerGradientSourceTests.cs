using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Tests.Graph;
using Kamerton.Educational.Tests.Parameter.Registry;
using Kamerton.OptimizerSupport;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Optimizer;

/// <summary>Verifies gradient sources are completely authenticated before optimizer arithmetic.</summary>
public sealed class OptimizerGradientSourceTests
{
    /// <summary>Verifies the production adapter exposes exact bounded metadata and values.</summary>
    [Fact]
    public void ShouldAuthenticateExactInventoryWhenGradientRegistryIsComplete()
    {
        // Given: An immutable engine registry behind the runner-owned optimizer adapter
        ParameterRegistry parameters = GradientRegistryTestData.CreateParameterRegistry();
        GradientCandidateFixture fixture = GradientRegistryTestData.Candidates(parameters);
        GradientRegistry gradients = GradientRegistry.Create(parameters, fixture.Candidates);
        ParameterShapePlan plan = Plan();
        IOptimizerGradientSource source = new OptimizerGradientSourceAdapter(gradients);
        float[] destination = new float[2];

        // When: The optimizer authenticates the inventory and copies an interior block
        OptimizerGradientInventory inventory = OptimizerGradientInventory.Authenticate(plan, source);
        inventory.CopyGradientBlock(parameterIndex: 0, elementOffset: 1, destination);
        inventory.RequireUnchanged();

        // Then: Values, descriptor order, and source generation are exact
        Assert.Equal([0.5F, 0.75F], destination);
        Assert.Equal(parameters.Count, source.Count);
        Assert.Equal(parameters[0].Name, source.GetDescriptor(0).Name);
        Assert.Equal(parameters.ParameterGenerationId.Value, inventory.SourceParameterGenerationId.Value);
    }

    /// <summary>Verifies every malformed or unstable source refuses authentication.</summary>
    /// <param name="mutation">The single provider mutation to apply.</param>
    [Theory]
    [InlineData("missing-entry", Label = "reported-count-missing-entry")]
    [InlineData("extra-entry", Label = "reported-count-extra-entry")]
    [InlineData("wrong-name", Label = "descriptor-wrong-name")]
    [InlineData("wrong-shape", Label = "descriptor-wrong-shape")]
    [InlineData("missing-descriptor", Label = "descriptor-missing")]
    [InlineData("generation-changes", Label = "generation-changes-during-authentication")]
    [InlineData("count-changes", Label = "count-changes-during-authentication")]
    [InlineData("provider-throws", Label = "provider-throws-on-late-entry")]
    public void ShouldRejectInventoryWhenGradientSourceIsInvalid(string mutation)
    {
        // Given: A complete parameter plan and one source-boundary mutation
        ParameterShapePlan plan = Plan();
        MutableOptimizerGradientSource source = new(plan, mutation);
        OptimizerGradientInventory? published = null;

        // When: The optimizer authenticates the entire gradient source
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            published = OptimizerGradientInventory.Authenticate(plan, source)
        );

        // Then: The mutation is observed before an inventory is returned
        Assert.Null(published);
        Assert.False(string.IsNullOrWhiteSpace(error.Message));
    }

    /// <summary>Verifies every observed nonfinite value keeps its strict failure class.</summary>
    /// <param name="mutation">The nonfinite or incomplete provider mutation.</param>
    [Theory]
    [InlineData("not-a-number", Label = "gradient-not-a-number")]
    [InlineData("positive-infinity", Label = "gradient-positive-infinity")]
    [InlineData("negative-infinity", Label = "gradient-negative-infinity")]
    [InlineData("incomplete-copy", Label = "gradient-block-incomplete")]
    public void ShouldPreserveStrictFailureClassWhenGradientIsNonfinite(string mutation)
    {
        // Given: A source whose copied block contains an observed nonfinite value
        ParameterShapePlan plan = Plan();
        MutableOptimizerGradientSource source = new(plan, mutation);

        // When: Complete gradient authentication inspects every copied value
        NonFiniteException error = Assert.Throws<NonFiniteException>(() =>
            OptimizerGradientInventory.Authenticate(plan, source)
        );

        // Then: The strict arithmetic class remains available to the runner's exit mapping
        Assert.Contains("finite", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies post-authentication identity drift is detected before completion.</summary>
    /// <param name="mutation">The stable field that changes after authentication.</param>
    [Theory]
    [InlineData("generation-changes-after-authentication", Label = "generation-drift")]
    [InlineData("count-changes-after-authentication", Label = "count-drift")]
    public void ShouldRejectInventoryWhenGradientSourceChangesAfterAuthentication(string mutation)
    {
        // Given: A source that remains stable through authentication and then changes
        ParameterShapePlan plan = Plan();
        MutableOptimizerGradientSource source = new(plan, mutation);
        OptimizerGradientInventory inventory = OptimizerGradientInventory.Authenticate(plan, source);
        float[] destination = new float[1];

        // When: A bounded read completes and the optimizer rechecks the authenticated source
        inventory.CopyGradientBlock(parameterIndex: 0, elementOffset: 0, destination);
        OptimizerException error = Assert.Throws<OptimizerException>(inventory.RequireUnchanged);

        // Then: Drift is rejected before a parameter transaction can complete
        Assert.Equal(1.0F, destination[0]);
        Assert.Contains("changed", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies adapter reads reject empty or out-of-bounds blocks.</summary>
    /// <param name="elementOffset">The requested logical offset.</param>
    /// <param name="destinationLength">The requested destination length.</param>
    [Theory]
    [InlineData(0, 0, Label = "empty-destination")]
    [InlineData(4, 1, Label = "offset-at-tensor-end")]
    [InlineData(3, 2, Label = "range-crosses-tensor-end")]
    [InlineData(ulong.MaxValue, 1, Label = "range-overflows-uint64")]
    public void ShouldRejectCopyWhenAdapterGradientRangeIsInvalid(ulong elementOffset, int destinationLength)
    {
        // Given: A four-element gradient tensor behind the production adapter
        ParameterRegistry parameters = GradientRegistryTestData.CreateParameterRegistry();
        GradientCandidateFixture fixture = GradientRegistryTestData.Candidates(parameters);
        GradientRegistry gradients = GradientRegistry.Create(parameters, fixture.Candidates);
        IOptimizerGradientSource source = new OptimizerGradientSourceAdapter(gradients);
        float[] destination = new float[destinationLength];

        // When: The optimizer requests an invalid logical block
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            source.CopyGradientBlock(0, elementOffset, destination)
        );

        // Then: The request refuses without partially changing the destination
        Assert.All(destination, value => Assert.Equal(0, BitConverter.SingleToInt32Bits(value)));
        Assert.False(string.IsNullOrWhiteSpace(error.Message));
    }

    private static ParameterShapePlan Plan()
    {
        return ParameterShapePlan.Create(ParameterRegistryTestData.Configuration(outputBias: true));
    }
}

/// <summary>Test-only mutable implementation of the optimizer-owned gradient port.</summary>
internal sealed class MutableOptimizerGradientSource : IOptimizerGradientSource
{
    private const string ChangedGeneration = "2222222222222222222222222222222222222222222222222222222222222222";
    private const string InitialGeneration = "1111111111111111111111111111111111111111111111111111111111111111";
    private readonly string mutation;
    private readonly ParameterShapePlan parameterPlan;

    internal MutableOptimizerGradientSource(ParameterShapePlan parameterPlan, string mutation)
    {
        this.parameterPlan = parameterPlan;
        this.mutation = mutation;
    }

    public int Count
    {
        get
        {
            CountReadCount++;
            return mutation switch
            {
                "missing-entry" => parameterPlan.Count - 1,
                "extra-entry" => parameterPlan.Count + 1,
                "count-changes" when CountReadCount > 1 => parameterPlan.Count + 1,
                "count-changes-after-authentication" when CountReadCount > 2 => parameterPlan.Count + 1,
                _ => parameterPlan.Count,
            };
        }
    }

    public OptimizerParameterGenerationId SourceParameterGenerationId
    {
        get
        {
            GenerationReadCount++;
            bool changed =
                mutation == "generation-changes" && GenerationReadCount > 1
                || mutation == "generation-changes-after-authentication" && GenerationReadCount > 2;
            return OptimizerParameterGenerationId.Parse(changed ? ChangedGeneration : InitialGeneration);
        }
    }

    private int CountReadCount { get; set; }

    private int GenerationReadCount { get; set; }

    public void CopyGradientBlock(int index, ulong elementOffset, Span<float> destination)
    {
        if (mutation == "provider-throws" && index == parameterPlan.Count - 1)
        {
            throw new OptimizerException("Injected late gradient provider failure.");
        }

        if (mutation == "incomplete-copy")
        {
            destination[..^1].Fill(1.0F);
            return;
        }

        destination.Fill(1.0F);
        if (index == 0 && destination.Length > 0)
        {
            destination[0] = mutation switch
            {
                "not-a-number" => float.NaN,
                "positive-infinity" => float.PositiveInfinity,
                "negative-infinity" => float.NegativeInfinity,
                _ => destination[0],
            };
        }
    }

    public OptimizerRegistryEntryDescriptor GetDescriptor(int index)
    {
        ParameterShapeDescriptor descriptor = parameterPlan[index];
        return mutation switch
        {
            "wrong-name" when index == 0 => new OptimizerRegistryEntryDescriptor(
                parameterPlan[^2].Name,
                descriptor.Shape
            ),
            "wrong-shape" when index == 0 => new OptimizerRegistryEntryDescriptor(
                descriptor.Name,
                new TensorShape([descriptor.Shape.ElementCount, 1UL])
            ),
            "missing-descriptor" when index == 0 => null!,
            _ => new OptimizerRegistryEntryDescriptor(descriptor.Name, descriptor.Shape),
        };
    }
}
