using System;
using System.Collections;
using System.Collections.Generic;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Tests.Parameter.Registry;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Graph;

/// <summary>Verifies complete immutable engine-owned gradient registry admission.</summary>
public sealed class GradientRegistryTests
{
    /// <summary>Verifies exact order, source binding, and private ownership.</summary>
    [Fact]
    public void ShouldPublishCompleteOwnedRegistryWhenGradientsMatchParameters()
    {
        // Given: A parameter registry and complete canonical gradient candidates
        ParameterRegistry parameters = GradientRegistryTestData.CreateParameterRegistry();
        GradientCandidateFixture fixture = GradientRegistryTestData.Candidates(parameters);

        // When: The engine admits the complete gradient snapshot
        GradientRegistry gradients = GradientRegistry.Create(parameters, fixture.Candidates);
        float[] capturedFirst = gradients[0].Tensor.GetReadOnlyStorage<float>().ToArray();
        foreach (float[] storage in fixture.Storage)
        {
            Array.Fill(storage, 999.0F);
        }

        // Then: Canonical metadata and independently owned bytes remain source-generation bound
        Assert.Equal(parameters.Count, gradients.Count);
        Assert.Equal(parameters.ParameterGenerationId, gradients.SourceParameterGenerationId);
        Assert.Equal(parameters[0].Name, gradients[0].Name);
        Assert.Equal(capturedFirst, gradients[0].Tensor.GetReadOnlyStorage<float>().ToArray());
        Assert.NotEqual(fixture.Candidates[0].Tensor.StorageIdentity, gradients[0].Tensor.StorageIdentity);
    }

    /// <summary>Pins logical rank-one capture independently of the source stride and offset.</summary>
    [Fact]
    public void ShouldOwnLogicalBiasValuesWhenGradientSourceIsStrided()
    {
        // Given: The two output-bias gradients are separated by padding and begin at a nonzero offset.
        ParameterRegistry parameters = GradientRegistryTestData.CreateParameterRegistry();
        GradientCandidateFixture fixture = GradientRegistryTestData.Candidates(parameters);
        int biasIndex = fixture.Candidates.FindIndex(candidate =>
            candidate.Name.CanonicalName == "output_projection.bias"
        );
        GradientRegistryCandidate bias = fixture.Candidates[biasIndex];
        float[] sourceStorage = [99.0F, -0.25F, 99.0F, 0.75F];
        TensorView source = TensorView.Admit(
            sourceStorage,
            bias.Tensor.Shape,
            stridesElements: [2],
            storageOffsetElements: 1,
            storageExtentElements: (ulong)sourceStorage.Length,
            axisOrder: [0],
            new NormalizedLayoutTransform([0], [2]),
            ElementDType.Binary32
        );
        fixture.Candidates[biasIndex] = new GradientRegistryCandidate(bias.Name, source);

        // When: The registry captures its own gradient storage, then the caller overwrites the source.
        TensorView captured = GradientRegistry.Create(parameters, fixture.Candidates).GetTensor(bias.Name);
        Array.Fill(sourceStorage, 99.0F);

        // Then: The owned gradient retains just the exact logical values, in order and without padding.
        Assert.Equal([-0.25F, 0.75F], captured.GetReadOnlyStorage<float>().ToArray());
        Assert.Equal(TensorViewClass.ContiguousZeroOffsetRowMajor, captured.ViewClass);
        Assert.NotEqual(source.StorageIdentity, captured.StorageIdentity);
    }

    /// <summary>Verifies one malformed inventory relation refuses complete publication.</summary>
    /// <param name="mutation">The single candidate-inventory mutation.</param>
    [Theory]
    [InlineData("missing-entry", Label = "missing-entry")]
    [InlineData("extra-entry", Label = "extra-entry")]
    [InlineData("wrong-name", Label = "wrong-name")]
    [InlineData("wrong-shape", Label = "wrong-shape")]
    [InlineData("wrong-dtype", Label = "wrong-dtype")]
    [InlineData("reordered", Label = "reordered-equal-shaped-entries")]
    public void ShouldRejectRegistryWhenCandidateInventoryIsInvalid(string mutation)
    {
        // Given: A complete candidate inventory with one structural mutation
        ParameterRegistry parameters = GradientRegistryTestData.CreateParameterRegistry();
        GradientCandidateFixture fixture = GradientRegistryTestData.Candidates(parameters);
        ApplyInventoryMutation(parameters, fixture.Candidates, mutation);

        // When: Complete gradient admission authenticates the mutated inventory
        GradientRegistryException error = Assert.Throws<GradientRegistryException>(() =>
            GradientRegistry.Create(parameters, fixture.Candidates)
        );

        // Then: No registry is published and the rejection explains the invalid boundary
        Assert.False(string.IsNullOrWhiteSpace(error.Message));
    }

    /// <summary>Verifies every nonfinite fp32 class refuses complete publication.</summary>
    /// <param name="nonfinite">The nonfinite gradient value.</param>
    [Theory]
    [InlineData(float.NaN, Label = "not-a-number")]
    [InlineData(float.PositiveInfinity, Label = "positive-infinity")]
    [InlineData(float.NegativeInfinity, Label = "negative-infinity")]
    public void ShouldRejectRegistryWhenGradientContainsNonfiniteValue(float nonfinite)
    {
        // Given: A complete gradient candidate set containing one nonfinite value
        ParameterRegistry parameters = GradientRegistryTestData.CreateParameterRegistry();
        GradientCandidateFixture fixture = GradientRegistryTestData.Candidates(parameters);
        fixture.Storage[^1][^1] = nonfinite;

        // When: The engine snapshots and validates the candidate values
        NonFiniteException error = Assert.Throws<NonFiniteException>(() =>
            GradientRegistry.Create(parameters, fixture.Candidates)
        );

        // Then: The entire registry refuses without changing caller-owned storage
        Assert.Equal(nonfinite, fixture.Storage[^1][^1]);
        Assert.Contains("finite", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies collection instability cannot masquerade as a complete snapshot.</summary>
    [Fact]
    public void ShouldRejectRegistryWhenCandidateCountChangesDuringCapture()
    {
        // Given: A complete list whose reported count changes after candidate capture
        ParameterRegistry parameters = GradientRegistryTestData.CreateParameterRegistry();
        GradientCandidateFixture fixture = GradientRegistryTestData.Candidates(parameters);
        ChangingGradientCandidateList changing = new(fixture.Candidates);

        // When: The engine performs bounded candidate capture
        GradientRegistryException error = Assert.Throws<GradientRegistryException>(() =>
            GradientRegistry.Create(parameters, changing)
        );

        // Then: The unstable collection refuses complete publication
        Assert.Contains("changed", error.Message, StringComparison.Ordinal);
    }

    private static void ApplyInventoryMutation(
        ParameterRegistry parameters,
        List<GradientRegistryCandidate> candidates,
        string mutation
    )
    {
        switch (mutation)
        {
            case "missing-entry":
                candidates.RemoveAt(candidates.Count - 1);
                break;
            case "extra-entry":
                candidates.Add(candidates[^1]);
                break;
            case "wrong-name":
                candidates[0] = new GradientRegistryCandidate(parameters[^2].Name, candidates[0].Tensor);
                break;
            case "wrong-shape":
                candidates[0] = new GradientRegistryCandidate(
                    candidates[0].Name,
                    TensorView.AdmitContiguous([1.0F, 2.0F, 3.0F, 4.0F], new TensorShape([1, 4]), ElementDType.Binary32)
                );
                break;
            case "wrong-dtype":
                BFloat16 one = BitConverter.UInt16BitsToBFloat16(0x3F80);
                candidates[0] = new GradientRegistryCandidate(
                    candidates[0].Name,
                    TensorView.AdmitContiguous([one, one, one, one], candidates[0].Tensor.Shape, ElementDType.BFloat16)
                );
                break;
            case "reordered":
                (candidates[2], candidates[3]) = (candidates[3], candidates[2]);
                break;
            default:
                throw new InvalidOperationException("Unknown test mutation.");
        }
    }
}

internal static class GradientRegistryTestData
{
    internal static ParameterRegistry CreateParameterRegistry()
    {
        ModelConfiguration configuration = ParameterRegistryTestData.Configuration(outputBias: true);
        CandidateFixture fixture = ParameterRegistryTestData.Candidates(configuration);
        return Kamerton.Educational.Engine.Parameter.ParameterRegistry.CreateInitial(configuration, fixture.Candidates);
    }

    internal static GradientCandidateFixture Candidates(ParameterRegistry parameters)
    {
        List<GradientRegistryCandidate> candidates = [with(parameters.Count)];
        List<float[]> storage = [with(parameters.Count)];
        float nextValue = 0.25F;
        for (int parameterIndex = 0; parameterIndex < parameters.Count; parameterIndex++)
        {
            ParameterRegistryEntry parameter = parameters[parameterIndex];
            float[] values = new float[checked((int)parameter.Tensor.Shape.ElementCount)];
            for (int elementIndex = 0; elementIndex < values.Length; elementIndex++)
            {
                values[elementIndex] = nextValue;
                nextValue += 0.25F;
            }

            storage.Add(values);
            candidates.Add(
                new GradientRegistryCandidate(
                    parameter.Name,
                    TensorView.AdmitContiguous(values, parameter.Tensor.Shape, ElementDType.Binary32)
                )
            );
        }

        return new GradientCandidateFixture(candidates, storage);
    }
}

internal sealed record GradientCandidateFixture(List<GradientRegistryCandidate> Candidates, List<float[]> Storage);

internal sealed class ChangingGradientCandidateList : IReadOnlyList<GradientRegistryCandidate>
{
    private readonly IReadOnlyList<GradientRegistryCandidate> candidates;

    internal ChangingGradientCandidateList(IReadOnlyList<GradientRegistryCandidate> candidates)
    {
        this.candidates = candidates;
    }

    public int Count
    {
        get
        {
            CountReadCount++;
            return CountReadCount == 1 ? candidates.Count : candidates.Count + 1;
        }
    }

    public GradientRegistryCandidate this[int index] => candidates[index];

    private int CountReadCount { get; set; }

    public IEnumerator<GradientRegistryCandidate> GetEnumerator()
    {
        return candidates.GetEnumerator();
    }

    IEnumerator IEnumerable.GetEnumerator()
    {
        return GetEnumerator();
    }
}
