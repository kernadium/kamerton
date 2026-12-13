using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Runner.Forward;
using Xunit;

namespace Kamerton.Educational.Tests.Graph;

/// <summary>Optional observations borrow fresh stage outputs without creating another backward authority.</summary>
public sealed class ForwardObservationTests
{
    /// <summary>A later prediction cannot reuse any previously observed activation buffer.</summary>
    /// <param name="bfloat16">Whether the stored stages use BF16 rather than FP32.</param>
    [Theory]
    [InlineData(false, Label = "fp32-observer-storage-lifetime")]
    [InlineData(true, Label = "bf16-observer-storage-lifetime")]
    public void ShouldPreserveObservedBytesWhenAnotherPredictionCompletes(bool bfloat16)
    {
        // Given: One real graph, an observing pass and its immutable generation-bound parameters.
        ModelConfiguration model = EducationalGraphTestFixture.Configuration();
        ParameterRegistry master = EducationalGraphTestFixture.MasterParameters(model);
        ValidatedExecutionConfiguration route = EducationalGraphTestFixture.Execution(
            bfloat16 ? EducationalExecutionProfile.Bfloat16Conformance : EducationalExecutionProfile.Fp32Diagnostic
        );
        ComputeParameterRegistry compute = ComputeParameterRegistry.Create(
            model,
            master,
            route,
            new Model(model, route.Profile)
        );
        RetainedBlock observer = new();
        _ = compute.Model.Forward(
            EducationalGraphTestFixture.Binary32([2F], [1, 1]),
            new ForwardPass(compute, route, observer)
        );
        Assert.Equal(1, observer.Count);
        byte[] up = ForwardTensorArtifacts.Capture("up", observer.Values.Signals.UpProjection).Payload.ToArray();
        byte[] activation = ForwardTensorArtifacts
            .Capture("activation", observer.Values.Activation.Values)
            .Payload.ToArray();
        byte[] next = ForwardTensorArtifacts.Capture("next", observer.Values.Next.Values).Payload.ToArray();
        // When: The same structural model evaluates different input without recording a cache.
        _ = GraphForward.Predict(
            model,
            EducationalGraphTestFixture.Workload(),
            compute,
            EducationalGraphTestFixture.Binary32([-1F], [1, 1]),
            "later-prediction",
            route
        );
        // Then: The handed-over BF16/FP32 storage still contains the original complete stage bytes.
        Assert.Equal(up, ForwardTensorArtifacts.Capture("up", observer.Values.Signals.UpProjection).Payload.ToArray());
        Assert.Equal(
            activation,
            ForwardTensorArtifacts.Capture("activation", observer.Values.Activation.Values).Payload.ToArray()
        );
        Assert.Equal(next, ForwardTensorArtifacts.Capture("next", observer.Values.Next.Values).Payload.ToArray());
    }

    private sealed class RetainedBlock : IForwardObserver
    {
        internal int Count { get; private set; }
        internal BlockForwardValues Values { get; private set; }

        public void ObserveBlock(int blockNumber, in BlockForwardValues values)
        {
            Assert.Equal(0, blockNumber);
            Count++;
            Values = values;
        }

        public void ObserveCompleted(in ModelForwardValues values) { }
    }
}

/// <summary>Measures caller allocations without concurrent test collections.</summary>
[Collection(nameof(SerialAllocationMeasurements))]
[Trait("Category", "Allocation")]
public sealed class ForwardObservationAllocationTests
{
    /// <summary>The null observer never attempts to construct a record from an absent stage.</summary>
    [Fact]
    public void ShouldRetainNothingWhenPredictionUsesTheNullObserver()
    {
        // Given: A no-op observer with no stage data or per-pass storage.
        IForwardObserver observer = Assert.IsAssignableFrom<IForwardObserver>(NullForwardObserver.Instance);
        BlockForwardValues block = default;
        ModelForwardValues completed = default;
        observer.ObserveBlock(0, in block);
        observer.ObserveCompleted(in completed);
        // When: The ordinary callback receives a default view that a recorder could not consume.
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int index = 0; index < 1000; index++)
        {
            observer.ObserveBlock(0, in block);
            observer.ObserveCompleted(in completed);
        }
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        // Then: Actual interface calls allocate no managed bytes or retain a per-pass recorder.
        Assert.Same(observer, NullForwardObserver.Instance);
        Assert.Equal(0L, allocated);
    }
}
