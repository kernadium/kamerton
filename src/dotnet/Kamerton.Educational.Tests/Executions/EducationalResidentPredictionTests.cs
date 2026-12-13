using System;
using System.Linq;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Tests.Tensor.View;
using Kamerton.RunnerSupport;
using Xunit;
using static Kamerton.Educational.Tests.Executions.EducationalExecutionTestContext;

namespace Kamerton.Educational.Tests.Executions;

/// <summary>Actual neuron execution and prepared-generation lifetimes through the ordinary package owner.</summary>
public sealed class EducationalResidentPredictionTests
{
    /// <summary>Every repeated input executes the neuron graph, including a final partial cycle.</summary>
    [Theory]
    [InlineData(false, 8, Label = "fp32-partial-cycle")]
    [InlineData(true, 11, Label = "bf16-repeated-cycle")]
    public void ShouldReusePreparedWeightsAndExecuteAllForwardsWhenInputsCycle(bool bfloat16, int count)
    {
        // Given: One graph-only native owner and a bounded list of independent inputs.
        EducationalExecution owner = FixedGraph(bfloat16);
        ComputeParameterRegistry prepared = Compute(owner);
        TensorView[] inputs = [Input(), Values([-0.5F, 0.25F], 1, 2), Values([0.75F, -0.125F], 1, 2)];
        ulong before = prepared.Model.CompletedProjectionCount;
        // When: The production sequence adapter executes complete and partial cycles.
        ForwardSequenceInput<TensorView>[] cycle =
        [
            .. inputs.Select((input, index) => new ForwardSequenceInput<TensorView>(input, "input-" + index)),
        ];
        TensorView actual = ForwardSequenceExecution.Predict(cycle, count, (input, identity) =>
            owner.Predict(PredictionWorkload(), input, identity)
        );
        // Then: All actual neuron forwards completed; no compute, optimizer or retained-cache owner appeared.
        Assert.Equal(before + checked((ulong)count * 5), prepared.Model.CompletedProjectionCount);
        EducationalExecution control = FixedGraph(bfloat16);
        TensorBitAssertions.Equal(
            control.Predict(PredictionWorkload(), inputs[(count - 1) % inputs.Length], "last-control"),
            actual
        );
        TensorView first = control.Predict(PredictionWorkload(), inputs[0], "first-control");
        Assert.NotEqual(PredictionTensorValues.ReadLanes(first), PredictionTensorValues.ReadLanes(actual));
    }

    /// <summary>A graph-only owner preserves one prepared generation without retaining backward authority.</summary>
    [Theory]
    [InlineData(false, Label = "fp32-prepared-owner")]
    [InlineData(true, Label = "bf16-prepared-owner")]
    public void ShouldKeepPreparedWeightsWhenTheSameInputIsPredictedAgain(bool bfloat16)
    {
        // Given: One real graph-only owner and its immutable prepared generation.
        EducationalExecution owner = FixedGraph(bfloat16);
        ComputeParameterRegistry prepared = Compute(owner);
        // When: Actual graph computation repeats the same input.
        owner.Predict(PredictionWorkload(), Input(), "first");
        owner.Predict(PredictionWorkload(), Input(), "repeated");
        // Then: Weights are reused, but no optimizer or backward-cache authority is created.
        Assert.Same(prepared, Compute(owner));
        Assert.Null(owner.OptimizerConfiguration);
        Assert.Null(owner.Snapshot.UpdateCount);
    }

    /// <summary>Managed training publishes a new immutable prepared generation automatically.</summary>
    [Theory]
    [InlineData(false, Label = "fp32-managed-generation")]
    [InlineData(true, Label = "bf16-managed-generation")]
    public void ShouldPrepareCurrentWeightsWhenTheOwnerCompletesTraining(bool bfloat16)
    {
        // Given: An ordinary training owner with a captured prepared generation.
        EducationalExecution owner = Training(bfloat16);
        ComputeParameterRegistry before = Compute(owner);
        // When: Its own public training step changes the current primaries.
        owner.TrainStep(Workload(), Input(), Target(false), "managed-generation");
        // Then: Prediction agrees with independent adoption of those current weights, not old storage.
        Assert.NotSame(before, Compute(owner));
        EducationalExecution control = EducationalExecution.CreateGraph(
            Model(),
            Execution(bfloat16),
            owner.Snapshot.Parameters
        );
        TensorBitAssertions.Equal(
            control.Predict(PredictionWorkload(), Input(), "current-control"),
            owner.Predict(PredictionWorkload(), Input(), "managed-current")
        );
    }

    /// <summary>Explicit external adoption invalidates only the graph owner's prior prepared generation.</summary>
    [Theory]
    [InlineData(false, Label = "fp32-current-generation")]
    [InlineData(true, Label = "bf16-current-generation")]
    public void ShouldPrepareChangedWeightsWhenAnExternalGenerationIsAdopted(bool bfloat16)
    {
        // Given: A training owner and a graph-only consumer of its initial FP32 primaries.
        EducationalExecution training = Training(bfloat16);
        EducationalExecution graph = EducationalExecution.CreateGraph(
            Model(),
            Execution(bfloat16),
            training.Snapshot.Parameters
        );
        ComputeParameterRegistry oldGraph = Compute(graph);
        // When: A real train step changes weights and its entire primary generation is adopted externally.
        training.TrainStep(Workload(), Input(), Target(false), "managed-update");
        graph.AdoptGraphWeights(training.Snapshot.Parameters);
        // Then: The graph prepares current weights, preserving independent storage and bitwise output agreement.
        Assert.NotSame(oldGraph, Compute(graph));
        TensorBitAssertions.Equal(
            training.Predict(PredictionWorkload(), Input(), "managed-current"),
            graph.Predict(PredictionWorkload(), Input(), "external-current")
        );
        Assert.NotEqual(oldGraph.ParameterGenerationId, Compute(graph).ParameterGenerationId);
    }

    /// <summary>Graph-only external adoption cannot silently replace a managed optimizer owner's generation.</summary>
    [Fact]
    public void ShouldRefuseExternalAdoptionWhenTheOwnerContainsTrainingState()
    {
        // Given: An ordinary training execution and a valid complete parameter generation.
        EducationalExecution owner = Training();
        // When: External graph-only adoption is attempted on that managed owner.
        Assert.Throws<InvalidOperationException>(() => owner.AdoptGraphWeights(owner.Snapshot.Parameters));
        // Then: The original managed optimizer remains present.
        Assert.NotNull(owner.OptimizerConfiguration);
    }

    private static ComputeParameterRegistry Compute(EducationalExecution owner)
    {
        ComputeParameterRegistry? prepared = null;
        owner.Predict(PredictionWorkload(), Input(), "observe-prepared-generation", (model, input, pass) =>
        {
            prepared = pass.Parameters;
            return model.Forward(input, pass).Values;
        });
        return prepared!;
    }

    private static EducationalExecution FixedGraph(bool bfloat16)
    {
        return EducationalExecution.CreateGraph(
            ResidentForwardProbe.Model,
            Execution(bfloat16),
            ResidentForwardProbe.Parameters(static (values, dimensions) => Values(values, dimensions))
        );
    }
}
