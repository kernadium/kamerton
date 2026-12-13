using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Tests.Parameter.Registry;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Optimizer.Parameter;

/// <summary>Verifies parameter sources are completely authenticated before state publication.</summary>
public sealed class OptimizerParameterSourceTests
{
    /// <summary>Verifies every malformed or unstable source refuses atomically.</summary>
    /// <param name="mutation">The single provider mutation to apply.</param>
    [Theory]
    [InlineData("missing-entry", Label = "missing-entry")]
    [InlineData("extra-entry", Label = "extra-entry")]
    [InlineData("wrong-name", Label = "wrong-name")]
    [InlineData("wrong-shape", Label = "wrong-shape")]
    [InlineData("generation-changes", Label = "generation-changes")]
    [InlineData("count-changes", Label = "count-changes")]
    [InlineData("provider-throws", Label = "provider-throws")]
    public void ShouldPublishNothingWhenParameterSourceIsInvalid(string mutation)
    {
        // Given: A complete parameter plan and one source-boundary mutation
        ParameterShapePlan plan = ParameterShapePlan.Create(ModelConfiguration());
        MutableOptimizerParameterSource source = new(plan, mutation);
        OptimizerState? published = null;

        // When: Fresh state creation authenticates the entire source
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            published = OptimizerStateFactory.Create(OptimizerConfiguration(), plan, source)
        );

        // Then: The mutation is observed before any state is returned
        Assert.Null(published);
        Assert.False(string.IsNullOrWhiteSpace(error.Message));
    }

    /// <summary>Verifies observed nonfinite parameter values retain strict classification.</summary>
    /// <param name="mutation">The nonfinite or incomplete provider mutation.</param>
    [Theory]
    [InlineData("not-a-number", Label = "not-a-number")]
    [InlineData("positive-infinity", Label = "positive-infinity")]
    [InlineData("negative-infinity", Label = "negative-infinity")]
    [InlineData("incomplete-copy", Label = "incomplete-copy")]
    public void ShouldPreserveStrictFailureClassWhenParameterIsNonfinite(string mutation)
    {
        // Given: A parameter source whose copied block contains an observed nonfinite value
        ParameterShapePlan plan = ParameterShapePlan.Create(ModelConfiguration());
        MutableOptimizerParameterSource source = new(plan, mutation);

        // When: Fresh-state admission authenticates every copied parameter value
        NonFiniteException error = Assert.Throws<NonFiniteException>(() =>
            OptimizerStateFactory.Create(OptimizerConfiguration(), plan, source)
        );

        // Then: The runner can retain the nonfinite exit classification
        Assert.Contains("finite", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies the optimizer generation value accepts only canonical SHA-256 text.</summary>
    /// <param name="value">The malformed generation identity.</param>
    [Theory]
    [InlineData("", Label = "empty")]
    [InlineData("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", Label = "too-short")]
    [InlineData("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", Label = "too-long")]
    [InlineData("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA", Label = "uppercase")]
    [InlineData("gggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggggg", Label = "non-hex")]
    public void ShouldRejectValueWhenGenerationIdentityIsNoncanonical(string value)
    {
        // Given: A string outside the canonical lowercase SHA-256 grammar
        static OptimizerParameterGenerationId Parse(string candidate)
        {
            return OptimizerParameterGenerationId.Parse(candidate);
        }

        // When: The optimizer-owned generation type validates the string
        OptimizerException error = Assert.Throws<OptimizerException>(() => Parse(value));

        // Then: The malformed identity is rejected with a stable explanation
        Assert.Contains("generation identity", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies the runner adapter exposes logical fp32 blocks without storage escape.</summary>
    [Fact]
    public void ShouldCopyExactValuesWhenAdapterRangeIsValid()
    {
        // Given: An engine-owned registry whose first matrix is [1,2,3,4]
        ModelConfiguration model = ModelConfiguration();
        CandidateFixture fixture = ParameterRegistryTestData.Candidates(model);
        ParameterRegistry registry = ParameterRegistry.CreateInitial(model, fixture.Candidates);
        IOptimizerParameterSource source = new OptimizerParameterSourceAdapter(registry);
        float[] destination = new float[2];

        // When: The optimizer requests an interior bounded block
        source.CopyParameterBlock(index: 0, elementOffset: 1, destination);

        // Then: The adapter copies the exact logical values and bound metadata
        Assert.Equal([2.0F, 3.0F], destination);
        Assert.Equal(registry.Count, source.Count);
        Assert.Equal(registry.ParameterGenerationId.Value, source.GenerationId.Value);
        Assert.Equal(registry[0].Name, source.GetDescriptor(0).Name);
    }

    /// <summary>Verifies a streaming consumer detects a post-authentication generation change.</summary>
    [Fact]
    public void ShouldRefuseCompletionWhenParameterGenerationChangesAfterAuthentication()
    {
        // Given: A source that stays stable during admission and changes before completion
        ParameterShapePlan plan = ParameterShapePlan.Create(ModelConfiguration());
        MutableOptimizerParameterSource source = new(plan, mutation: "generation-changes-after-authentication");
        OptimizerParameterInventory inventory = OptimizerParameterInventory.Authenticate(plan, source);

        // When: The bounded streaming consumer performs its final identity check
        OptimizerException error = Assert.Throws<OptimizerException>(inventory.RequireUnchanged);

        // Then: The stale generation is refused before a complete candidate can be published
        Assert.Contains("changed after", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies adapter requests cannot be empty or exceed one tensor.</summary>
    /// <param name="elementOffset">The requested logical offset.</param>
    /// <param name="destinationLength">The requested block length.</param>
    [Theory]
    [InlineData(0, 0, Label = "empty-destination")]
    [InlineData(4, 1, Label = "offset-at-end")]
    [InlineData(3, 2, Label = "range-crosses-end")]
    public void ShouldRejectRangeWhenAdapterBlockIsInvalid(ulong elementOffset, int destinationLength)
    {
        // Given: A four-element input matrix behind the production adapter
        ModelConfiguration model = ModelConfiguration();
        CandidateFixture fixture = ParameterRegistryTestData.Candidates(model);
        ParameterRegistry registry = ParameterRegistry.CreateInitial(model, fixture.Candidates);
        IOptimizerParameterSource source = new OptimizerParameterSourceAdapter(registry);
        float[] destination = new float[destinationLength];

        // When: An invalid block range is copied
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            source.CopyParameterBlock(0, elementOffset, destination)
        );

        // Then: The adapter refuses without altering the destination
        Assert.All(destination, value => Assert.Equal(0, BitConverter.SingleToInt32Bits(value)));
        Assert.False(string.IsNullOrWhiteSpace(error.Message));
    }

    /// <summary>Verifies impossible managed arrays refuse before registry traversal begins.</summary>
    [Fact]
    public void ShouldReadNoParametersWhenMomentExtentExceedsManagedArrayLimit()
    {
        // Given: A valid graph whose input matrix exceeds the runtime's one-array ceiling
        ModelConfiguration model = new(
            inputWidth: checked(Array.MaxLength + 1),
            modelWidth: 1,
            intermediateWidth: 1,
            blockCount: 1,
            outputWidth: 1,
            outputBias: false,
            rmsEpsilon: 1.0E-6
        );
        ParameterShapePlan plan = ParameterShapePlan.Create(model);
        MutableOptimizerParameterSource source = new(plan, mutation: "none");

        // When: Fresh optimizer-state creation preflights its managed arrays
        OptimizerException error = Assert.Throws<OptimizerException>(() =>
            OptimizerStateFactory.Create(OptimizerConfiguration(), plan, source)
        );

        // Then: The impossible representation refuses before reading any parameter block
        Assert.Equal(0, source.CopyCallCount);
        Assert.Contains("managed array", error.Message, StringComparison.Ordinal);
    }

    private static ModelConfiguration ModelConfiguration()
    {
        return new ModelConfiguration(
            inputWidth: 2,
            modelWidth: 2,
            intermediateWidth: 3,
            blockCount: 1,
            outputWidth: 2,
            outputBias: true,
            rmsEpsilon: 1.0E-6
        );
    }

    private static OptimizerConfiguration OptimizerConfiguration()
    {
        return new OptimizerConfiguration(
            OptimizerVariant.AdamW32,
            learningRate: 0.01,
            betaOne: 0.9,
            betaTwo: 0.99,
            optimizerEpsilon: 1.0E-8,
            weightDecay: 0.1,
            new OptimizerVariantPayload()
        );
    }
}

/// <summary>Test-only mutable implementation of the optimizer-owned parameter port.</summary>
internal sealed class MutableOptimizerParameterSource : IOptimizerParameterSource
{
    private const string InitialGeneration = "1111111111111111111111111111111111111111111111111111111111111111";
    private const string ChangedGeneration = "2222222222222222222222222222222222222222222222222222222222222222";
    private readonly string mutation;
    private readonly ParameterShapePlan parameterPlan;
    private int CountReads { get; set; }

    private int GenerationReads { get; set; }

    internal int CopyCallCount { get; private set; }

    internal MutableOptimizerParameterSource(ParameterShapePlan parameterPlan, string mutation)
    {
        this.parameterPlan = parameterPlan;
        this.mutation = mutation;
    }

    public int Count
    {
        get
        {
            CountReads++;
            return mutation switch
            {
                "missing-entry" => parameterPlan.Count - 1,
                "extra-entry" => parameterPlan.Count + 1,
                "count-changes" when CountReads > 1 => parameterPlan.Count + 1,
                _ => parameterPlan.Count,
            };
        }
    }

    public OptimizerParameterGenerationId GenerationId
    {
        get
        {
            GenerationReads++;
            bool changed =
                (mutation == "generation-changes" && GenerationReads > 1)
                || (mutation == "generation-changes-after-authentication" && GenerationReads > 2);
            string value = changed ? ChangedGeneration : InitialGeneration;
            return OptimizerParameterGenerationId.Parse(value);
        }
    }

    public void CopyParameterBlock(int index, ulong elementOffset, Span<float> destination)
    {
        CopyCallCount++;
        if (mutation == "provider-throws" && index == parameterPlan.Count - 1)
        {
            throw new OptimizerException("Injected late provider failure.");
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
            if (mutation == "incomplete-copy")
            {
                destination[^1] = float.NaN;
            }
        }
    }

    public OptimizerRegistryEntryDescriptor GetDescriptor(int index)
    {
        ParameterShapeDescriptor descriptor = parameterPlan[index];
        return mutation switch
        {
            "wrong-name" when index == 0 => new OptimizerRegistryEntryDescriptor(
                parameterPlan[1].Name,
                descriptor.Shape
            ),
            "wrong-shape" when index == 0 => new OptimizerRegistryEntryDescriptor(
                descriptor.Name,
                new TensorShape([descriptor.Shape.ElementCount, 1UL])
            ),
            _ => new OptimizerRegistryEntryDescriptor(descriptor.Name, descriptor.Shape),
        };
    }
}
