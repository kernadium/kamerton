using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Parameter;
using Xunit;
using static Kamerton.Optimized.Tests.Graph.OptimizedGraphTestContext;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;
using OptimizedGraphBackwardResult = Kamerton.Optimized.Engine.Graph.OptimizedGraphBackwardResult<float>;
using OptimizedGraphEngine = Kamerton.Optimized.Engine.Graph.OptimizedGraphEngine<float>;
using OptimizedGraphForwardResult = Kamerton.Optimized.Engine.Graph.OptimizedGraphForwardResult<float>;

namespace Kamerton.Optimized.Tests.Parameter;

/// <summary>Verifies dotnet_optimized owns complete bytes and derives their ordered generation identity.</summary>
public sealed class OptimizedParameterRegistryTests
{
    private const string ExpectedGeneration = "32daa30cb99c9c590aef1386965cf8d6b86e00e0cf72419eb0b1cb1685ae9797";

    /// <summary>Verifies ordered owned bytes, not a caller label, determine generation identity.</summary>
    [Fact]
    public void ShouldDeriveStableGenerationWhenCompleteOrderedOwnedBytesMatch()
    {
        // Given: Equal complete candidates and one candidate with a changed first value.
        ConfigurationRecord configuration = CreateConfiguration(outputBias: true);
        CandidateFixture firstFixture = Candidates(configuration);
        CandidateFixture equalFixture = Candidates(configuration);
        CandidateFixture changedFixture = Candidates(configuration);
        changedFixture.SourceStorage[0][0] = 0.75F;

        // When: Independent registries own and authenticate each complete candidate.
        OptimizedParameterRegistry first = OptimizedParameterRegistry.Create(configuration, firstFixture.Candidates);
        OptimizedParameterRegistry equal = OptimizedParameterRegistry.Create(configuration, equalFixture.Candidates);
        OptimizedParameterRegistry changed = OptimizedParameterRegistry.Create(
            configuration,
            changedFixture.Candidates
        );

        // Then: Equal bytes share a generation while changed bytes do not.
        Assert.Equal(ExpectedGeneration, first.ParameterGenerationId.Value);
        Assert.Equal(first.ParameterGenerationId, equal.ParameterGenerationId);
        Assert.NotEqual(first.ParameterGenerationId, changed.ParameterGenerationId);
        Assert.Equal(firstFixture.CandidateNames, first.Select(entry => entry.Name.CanonicalName));
    }

    /// <summary>Verifies source mutation between forward and backward cannot change registry bytes.</summary>
    [Fact]
    public void ShouldUseOwnedGenerationWhenCallerStorageMutatesAfterForward()
    {
        // Given: One registry-owned graph, one control graph, and their completed forwards.
        ConfigurationRecord configuration = CreateConfiguration(outputBias: true);
        CandidateFixture fixture = Candidates(configuration);
        OptimizedParameterRegistry parameters = OptimizedParameterRegistry.Create(configuration, fixture.Candidates);
        OptimizedGraphEngine engine = new(configuration, parameters);
        OptimizedGraphForwardResult forward = engine.Forward(
            configuration.WorkloadConfiguration!,
            ContiguousView([3, 4], [1, 2]),
            "owned_batch"
        );
        OptimizedGraphEngine control = CreateGraphEngine(configuration);
        OptimizedGraphForwardResult controlForward = control.Forward(
            configuration.WorkloadConfiguration!,
            ContiguousView([3, 4], [1, 2]),
            "owned_batch"
        );

        foreach (float[] source in fixture.SourceStorage)
        {
            Array.Fill(source, 99.0F);
        }

        // When: Backward executes after every caller-owned source array is overwritten.
        OptimizedGraphBackwardResult actual = engine.Backward(
            configuration.WorkloadConfiguration!,
            forward.ActivationCache,
            ContiguousView([0, 0], [1, 2]),
            "owned_batch"
        );
        OptimizedGraphBackwardResult expected = control.Backward(
            configuration.WorkloadConfiguration!,
            controlForward.ActivationCache,
            ContiguousView([0, 0], [1, 2]),
            "owned_batch"
        );

        // Then: Owned bytes, generation, and results remain equal to the control.
        AssertEqualGraphResults(expected, actual);
        Assert.Equal(ExpectedGeneration, parameters.ParameterGenerationId.Value);
        AssertOwnedSnapshots(fixture, parameters);
    }

    /// <summary>Verifies canonical order is authenticated before a generation is published.</summary>
    [Fact]
    public void ShouldRejectCompleteCandidatesWhenEqualShapedEntriesAreReordered()
    {
        // Given: A complete candidate roster with two equal-shaped entries exchanged.
        ConfigurationRecord configuration = CreateConfiguration(outputBias: true);
        CandidateFixture fixture = Candidates(configuration);
        (fixture.Candidates[1], fixture.Candidates[5]) = (fixture.Candidates[5], fixture.Candidates[1]);

        // When: Registry admission authenticates canonical order.
        // Then: Reordered complete candidates are rejected before publication.
        Assert.Throws<ArgumentException>(() => OptimizedParameterRegistry.Create(configuration, fixture.Candidates));
    }

    private static CandidateFixture Candidates(ConfigurationRecord configuration)
    {
        ParameterShapePlan plan = ParameterShapePlan.Create(configuration.ModelConfiguration);
        List<OptimizedParameterCandidate> candidates = [with(plan.Count)];
        List<float[]> sourceStorage = [with(plan.Count)];
        List<float[]> snapshots = [with(plan.Count)];
        List<string> candidateNames = [with(plan.Count)];
        foreach (ParameterShapeDescriptor descriptor in plan)
        {
            float[] source = ValuesFor(descriptor);
            sourceStorage.Add(source);
            snapshots.Add((float[])source.Clone());
            candidateNames.Add(descriptor.Name.CanonicalName);
            candidates.Add(
                new OptimizedParameterCandidate(
                    descriptor.Name,
                    ContiguousView(source, descriptor.Shape.Dimensions.ToArray())
                )
            );
        }

        return new CandidateFixture(candidates, sourceStorage, snapshots, candidateNames);
    }

    private static void AssertEqualGraphResults(
        OptimizedGraphBackwardResult expected,
        OptimizedGraphBackwardResult actual
    )
    {
        Assert.Equal(expected.Loss.Values.ToArray(), actual.Loss.Values.ToArray());
        Assert.Equal(expected.InputGradient.Values.ToArray(), actual.InputGradient.Values.ToArray());
        Assert.Equal(expected.Gradients.Count, actual.Gradients.Count);
        for (int index = 0; index < expected.Gradients.Count; index++)
        {
            Assert.Equal(expected.Gradients[index].Name, actual.Gradients[index].Name);
            Assert.Equal(
                expected.Gradients[index].Tensor.Values.ToArray(),
                actual.Gradients[index].Tensor.Values.ToArray()
            );
        }
    }

    private static void AssertOwnedSnapshots(CandidateFixture fixture, OptimizedParameterRegistry parameters)
    {
        for (int index = 0; index < parameters.Count; index++)
        {
            FloatTensor owned = parameters[index].Tensor.BindDirectBinary32("test parameter");
            Assert.Equal(fixture.Snapshots[index], owned.Values.ToArray());
        }
    }

    private sealed record CandidateFixture(
        List<OptimizedParameterCandidate> Candidates,
        List<float[]> SourceStorage,
        List<float[]> Snapshots,
        List<string> CandidateNames
    );
}
