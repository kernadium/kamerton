using System;
using System.Numerics;
using System.Runtime.InteropServices;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Engine;
using Kamerton.Educational.Engine.ActivationCaches;
using Kamerton.Educational.Engine.Graph;
using Kamerton.Educational.Engine.Neurons;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer.Moments;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Tests.Executions;
using Kamerton.Educational.Tests.Graph;
using Xunit;

namespace Kamerton.Educational.Tests.Neurons;

/// <summary>
/// Checks debugger inspection against actual storage and generation ownership, not recomputed answers.
/// </summary>
public sealed class WhenANeuronIsInspected
{
    /// <summary>Declared per-neuron geometry agrees with the actual borrowed weight slices.</summary>
    /// <param name="bfloat16">Whether the pass stores BF16 weights.</param>
    /// <param name="neuronIndex">The first or a non-first intermediate unit.</param>
    [Theory]
    [InlineData(false, 0, Label = "fp32-first-weight-count")]
    [InlineData(false, 1, Label = "fp32-nonfirst-weight-count")]
    [InlineData(true, 0, Label = "bf16-first-weight-count")]
    [InlineData(true, 1, Label = "bf16-nonfirst-weight-count")]
    public void ShouldCountOnlyWeightParametersWhenANeuronIsBoundToAPass(bool bfloat16, int neuronIndex)
    {
        // Given: an asymmetric model whose residual and intermediate widths differ.
        RecordedPass pass = RecordPass(bfloat16);
        // When: a neuron in the non-first block borrows the actual pass's weights.
        NeuronView view = pass.Execution.InspectNeuron(pass.Forward, 1, neuronIndex, 0).Signals.View;
        ulong actualWeightCount = bfloat16
            ? ActualCount(view.TypedWeights<BFloat16>())
            : ActualCount(view.TypedWeights<float>());
        // Then: both debugger counts agree with weights only, not gradients, gains or moments.
        Assert.Equal(actualWeightCount, view.ParameterCount);
        Assert.Equal(actualWeightCount, view.Neuron.ParameterCount);

        static ulong ActualCount<StorageElement>(NeuronWeightViews<StorageElement> weights)
            where StorageElement : unmanaged
        {
            return checked(
                (ulong)weights.UpRow.Length + (ulong)weights.GateRow.Length + (ulong)weights.DownColumn.Count
            );
        }
    }

    /// <summary>Weight slices borrow the correct dtype and physical row/column storage.</summary>
    /// <param name="bfloat16">Whether the admitted compute profile stores BF16 weights.</param>
    [Theory]
    [InlineData(false, Label = "fp32-weight-slices")]
    [InlineData(true, Label = "bf16-weight-slices")]
    public void ShouldBorrowWeightStorageWhenANeuronViewIsExpanded(bool bfloat16)
    {
        // Given: a retained pass from one native parameter generation.
        RecordedPass pass = RecordPass(bfloat16);
        // When: the debugger expands this neuron's own typed slices, not the block matrices.
        NeuronView view = pass.Execution.InspectNeuron(pass.Forward, 0, 1, 0).Signals.View;
        // Then: the views alias the actual storage and retain its generation and dtype.
        Assert.Equal(pass.Execution.Snapshot.ParameterGenerationId, view.Generation);
        if (bfloat16)
        {
            AssertWeightViews<BFloat16>(view);
            Assert.IsType<BFloat16NeuronWeights>(view.Weights);
            Assert.Throws<DataTypeException>(() => view.TypedWeights<float>());
        }
        else
        {
            AssertWeightViews<float>(view);
            Assert.IsType<Binary32NeuronWeights>(view.Weights);
        }
    }

    /// <summary>Signal inspection reads the matching stored values rather than recomputing a neuron.</summary>
    /// <param name="bfloat16">Whether the pass uses BF16 compute storage.</param>
    [Theory]
    [InlineData(false, Label = "fp32-neuron-signals")]
    [InlineData(true, Label = "bf16-neuron-signals")]
    public void ShouldReadCachedSignalsWhenTheMatchingNeuronIsInspected(bool bfloat16)
    {
        // Given: an ordinary retained forward.
        RecordedPass pass = RecordPass(bfloat16);
        // When: one neuron is inspected at one example.
        NeuronInspection signals = pass.Execution.InspectNeuron(pass.Forward, 0, 1, 0).Signals;
        // Then: all three signals are exactly the corresponding stored cache entries.
        BlockActivationRecord block = pass.Forward.ActivationCache!.Blocks[0];
        Assert.Equal(TensorText.Read(block.UpProjection, 0, 1), signals.UpProjection);
        Assert.Equal(TensorText.Read(block.GateProjection, 0, 1), signals.GateProjection);
        Assert.Equal(TensorText.Read(block.GatedActivation, 0, 1), signals.GatedActivation);
    }

    /// <summary>Gradient inspection borrows the completed FP32 gradient slices of this pass.</summary>
    /// <param name="bfloat16">Whether forward/backward use BF16 compute storage.</param>
    [Theory]
    [InlineData(false, Label = "fp32-neuron-gradients")]
    [InlineData(true, Label = "bf16-neuron-gradients")]
    public void ShouldBorrowStoredGradientsWhenTheMatchingBackwardIsInspected(bool bfloat16)
    {
        // Given: a matching retained forward and completed backward.
        RecordedPass pass = RecordPass(bfloat16);
        // When: the runner joins this pass's stored parameter gradients.
        NeuronWeightViews<float> gradients = pass
            .Execution.InspectNeuron(pass.Forward, 0, 1, 0, pass.Backward)
            .Signals.ParameterGradients!.Value;
        // Then: the row aliases the original gradient array and the down column remains strided.
        Assert.True(MemoryMarshal.TryGetArray(gradients.UpRow, out ArraySegment<float> upGradient));
        Assert.Same(
            pass.Backward.Gradients["blocks.00000000.up_projection.weight"].GetStorageArray<float>(),
            upGradient.Array
        );
        Assert.Equal(
            TensorText.Read(pass.Backward.Gradients["blocks.00000000.down_projection.weight"], 2, 1),
            gradients.DownColumn[2]
        );
    }

    /// <summary>Small matrices retain FP32 AdamW memory and unchanged cohort ages during inspection.</summary>
    /// <param name="bfloat16">Whether the graph uses BF16 compute storage.</param>
    [Theory]
    [InlineData(false, Label = "fp32-neuron-memory")]
    [InlineData(true, Label = "bf16-neuron-memory")]
    public void ShouldReadUnchangedOptimizerMemoryWhenSmallMatrixMomentsAreInspected(bool bfloat16)
    {
        // Given: a completed backward without optimizer adoption.
        RecordedPass pass = RecordPass(bfloat16);
        // When: the runner inspects the optional optimizer-owned memory.
        NeuronOptimizerMemory memory = pass
            .Execution.InspectNeuron(pass.Forward, 0, 1, 0, pass.Backward)
            .OptimizerMemory!;
        // Then: the unchanged small-matrix representation and pre-update ages are visible.
        Assert.Equal(0.0F, memory.UpMoments.First[0].Value);
        Assert.IsType<Binary32MomentValue>(memory.UpMoments.First[0]);
        Assert.Equal(1.0F, memory.FirstBetaProduct);
        Assert.Equal(1.0F, memory.SecondBetaProduct);
        Assert.Equal(0UL, pass.Execution.Snapshot.UpdateCount);
    }

    /// <summary>Parameter adoption does not recreate model or neuron structure.</summary>
    [Fact]
    public void ShouldKeepModelAndNeuronIdentityWhenAnUpdateIsAdopted()
    {
        // Given: a model and neuron created before the update.
        UpdatedViews updated = AdoptUpdate();
        // When: the updated generation is bound by a new pass.
        NeuronView current = updated.Current;
        // Then: both structural objects are exactly the same instances.
        Assert.Same(updated.Model, updated.Execution.Model);
        Assert.Same(updated.Neuron, current.Neuron);
    }

    /// <summary>An old borrowed view retains its immutable bytes rather than being rebound on adoption.</summary>
    [Fact]
    public void ShouldKeepOldWeightBytesWhenANewGenerationIsAdopted()
    {
        // Given: an old view and a separately adopted new generation.
        UpdatedViews updated = AdoptUpdate();
        // When: the old row is inspected again.
        float[] oldValues = updated.OldView.TypedWeights<float>().UpRow.ToArray();
        // Then: its original bytes and generation remain distinct from the new view.
        Assert.NotEqual(updated.OldView.Generation, updated.Current.Generation);
        Assert.Equal(updated.RetainedRow, oldValues);
    }

    /// <summary>A new generation's view cannot inspect an old generation's cache.</summary>
    [Fact]
    public void ShouldRefuseOldCacheWhenTheNeuronViewBindsANewGeneration()
    {
        // Given: an adopted update and views from the two generations.
        UpdatedViews updated = AdoptUpdate();
        // When: the new view receives the old cache.
        // Then: generation admission refuses rather than mixing the values.
        Assert.Throws<ParameterRegistryException>(() =>
            updated.Current.Inspect(updated.OldForward.ActivationCache!, 0)
        );
    }

    /// <summary>The execution owner cannot reopen an old forward after a new latest pass.</summary>
    [Fact]
    public void ShouldRefuseOldForwardWhenTheExecutionHasANewerRetainedPass()
    {
        // Given: a newer retained pass after an update.
        UpdatedViews updated = AdoptUpdate();
        // When: the owner is asked to inspect its stale forward.
        // Then: its existing latest-pass authority refuses the stale record.
        Assert.Throws<Kamerton.Educational.Kernels.OperatorException>(() =>
            updated.Execution.InspectNeuron(updated.OldForward, 0, 1, 0)
        );
    }

    /// <summary>
    /// Refuses gradients from another pass even when its parameter generation and batch label are unchanged.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-wrong-pass-same-generation")]
    [InlineData(true, Label = "bf16-wrong-pass-same-generation")]
    public void ShouldRefuseOtherPassGradientsWhenTwoForwardsShareTheirGenerationAndBatchLabel(bool bfloat16)
    {
        // Given: A completed backward, followed by another forward without any optimizer adoption.
        EducationalExecution execution = EducationalExecutionTestContext.Training(bfloat16);
        EducationalExecutionForwardResult first = execution.Forward(
            EducationalExecutionTestContext.Workload(),
            EducationalExecutionTestContext.Input(),
            "reused-label",
            EducationalExecutionTestContext.Target(false),
            retainActivationCache: true
        );
        EducationalExecutionBackwardResult backward = execution.Backward(
            EducationalExecutionTestContext.Workload(),
            first,
            EducationalExecutionTestContext.Target(false),
            "reused-label"
        );
        EducationalExecutionForwardResult second = execution.Forward(
            EducationalExecutionTestContext.Workload(),
            EducationalExecutionTestContext.Input(),
            "reused-label",
            EducationalExecutionTestContext.Target(false),
            retainActivationCache: true
        );

        // When: Inspection attempts to associate the old stored gradients with the new pass's signals.
        Kamerton.Educational.Kernels.OperatorException refusal =
            Assert.Throws<Kamerton.Educational.Kernels.OperatorException>(() =>
                execution.InspectNeuron(second, 0, 1, 0, backward)
            );

        // Then: Identical parameter generations and labels do not authorize a different forward/backward pairing.
        Assert.Equal(first.ActivationCache!.ParameterGenerationId, second.ActivationCache!.ParameterGenerationId);
        Assert.Equal(first.ActivationCache.BatchIdentity, second.ActivationCache.BatchIdentity);
        Assert.Equal(Kamerton.Educational.Kernels.OperatorException.StaleOrMissingCache, refusal.Code);
    }

    /// <summary>Pins proxy rendering to stored raw signals, including BF16 words widened exactly.</summary>
    [Theory]
    [InlineData(false, Label = "fp32-stored-debugger-signals")]
    [InlineData(true, Label = "bf16-stored-debugger-signals")]
    public void ShouldShowStoredValuesWhenTheSignalProxyIsExpanded(bool bfloat16)
    {
        // Given: One ordinary retained block record from the native graph.
        EducationalExecution execution = EducationalExecutionTestContext.Training(bfloat16);
        EducationalExecutionForwardResult forward = execution.Forward(
            EducationalExecutionTestContext.PredictionWorkload(),
            EducationalExecutionTestContext.Input(),
            "debugger-signals",
            retainActivationCache: true
        );
        BlockActivationRecord block = forward.ActivationCache!.Blocks[0];

        // When: The debugger's read-only proxy expands the stored raw projections.
        NeuronSignalRow[] rows = new NeuronSignalsDebugView(
            new NeuronSignals(block.UpProjection, block.GateProjection)
        ).Neurons;

        // Then: It displays the actual cache words and does not create or store a separate SiLU tensor.
        Assert.Equal(execution.ModelConfiguration.IntermediateWidth, rows.Length);
        for (int neuron = 0; neuron < rows.Length; neuron++)
        {
            Assert.Equal(neuron, rows[neuron].Neuron);
            Assert.Equal(TensorText.Read(block.UpProjection, 0, neuron), rows[neuron].UpProjection);
            Assert.Equal(TensorText.Read(block.GateProjection, 0, neuron), rows[neuron].GateProjection);
        }

        Assert.Contains(
            "gated activation",
            TensorText.Describe("gated activation", block.GatedActivation),
            StringComparison.Ordinal
        );
    }

    /// <summary>Verifies the runner exposes actual retained q8 blocks after an ordinary training update.</summary>
    [Fact]
    public void ShouldExposeDecodedBlockwiseMomentsWhenTheNeuronMatricesAreEligible()
    {
        // Given: The three neuron matrices each reach the unchanged 4096-element q8 threshold.
        ModelConfiguration configuration = new(1, 64, 64, 1, 1, false, 1.0E-6);
        EducationalExecution execution = EducationalExecutionTestContext.InitializedTraining(
            configuration,
            EducationalExecutionTestContext.Execution(false),
            EducationalExecutionTestContext.Optimizer(hybrid: true)
        );
        TensorView input = EducationalGraphTestFixture.Binary32([0.25F], [1, 1]);
        TensorView target = EducationalGraphTestFixture.Binary32([0.5F], [1, 1]);
        execution.TrainStep(EducationalGraphTestFixture.Workload(), input, target, "q8-update");
        EducationalExecutionSnapshot before = execution.Snapshot;
        EducationalExecutionForwardResult forward = execution.Forward(
            EducationalExecutionTestContext.PredictionWorkload(),
            input,
            "q8-inspection",
            retainActivationCache: true
        );

        // When: A neuron reads its real retained optimizer memory across a down-column physical block boundary.
        NeuronTrainingInspection inspected = execution.InspectNeuron(forward, 0, 1, 0);

        // Then: Up/gate rows share physical block zero; down is strided, and inspection does not adopt a generation.
        Assert.Equal(0, Assert.IsType<QuantizedMomentValue>(inspected.OptimizerMemory!.UpMoments.First[0]).BlockNumber);
        Assert.Equal(
            0,
            Assert.IsType<QuantizedMomentValue>(inspected.OptimizerMemory!.GateMoments.Second[0]).BlockNumber
        );
        QuantizedMomentValue down = Assert.IsType<QuantizedMomentValue>(
            inspected.OptimizerMemory!.DownMoments.First[4]
        );
        Assert.Equal(1, down.BlockNumber);
        Assert.True(float.IsFinite(down.Scale));
        Assert.InRange(down.Code, byte.MinValue, byte.MaxValue);
        Assert.Equal(before.ParameterGenerationId, execution.Snapshot.ParameterGenerationId);
        Assert.Equal(1UL, execution.Snapshot.UpdateCount);
    }

    private static RecordedPass RecordPass(bool bfloat16)
    {
        EducationalExecution execution = EducationalExecutionTestContext.Training(bfloat16, hybrid: true);
        EducationalExecutionForwardResult forward = execution.Forward(
            EducationalExecutionTestContext.Workload(),
            EducationalExecutionTestContext.Input(),
            "inspect-neuron",
            EducationalExecutionTestContext.Target(false),
            retainActivationCache: true
        );
        EducationalExecutionBackwardResult backward = execution.Backward(
            EducationalExecutionTestContext.Workload(),
            forward,
            EducationalExecutionTestContext.Target(false),
            "inspect-neuron"
        );
        return new RecordedPass(execution, forward, backward);
    }

    private static UpdatedViews AdoptUpdate()
    {
        EducationalExecution execution = EducationalExecutionTestContext.Training();
        Model model = execution.Model;
        Neuron neuron = model.Blocks[0].SwiGlu.Neurons[1];
        EducationalExecutionForwardResult oldForward = execution.Forward(
            EducationalExecutionTestContext.PredictionWorkload(),
            EducationalExecutionTestContext.Input(),
            "before-update",
            retainActivationCache: true
        );
        NeuronView oldView = execution.InspectNeuron(oldForward, 0, 1, 0).Signals.View;
        float[] retainedRow = oldView.TypedWeights<float>().UpRow.ToArray();
        execution.TrainStep(
            EducationalExecutionTestContext.Workload(),
            EducationalExecutionTestContext.Input(),
            EducationalExecutionTestContext.Target(false),
            "update"
        );
        EducationalExecutionForwardResult currentForward = execution.Forward(
            EducationalExecutionTestContext.PredictionWorkload(),
            EducationalExecutionTestContext.Input(),
            "after-update",
            retainActivationCache: true
        );
        NeuronView current = execution.InspectNeuron(currentForward, 0, 1, 0).Signals.View;
        return new UpdatedViews(execution, model, neuron, oldForward, oldView, retainedRow, current);
    }

    private sealed record RecordedPass(
        EducationalExecution Execution,
        EducationalExecutionForwardResult Forward,
        EducationalExecutionBackwardResult Backward
    );

    private sealed record UpdatedViews(
        EducationalExecution Execution,
        Model Model,
        Neuron Neuron,
        EducationalExecutionForwardResult OldForward,
        NeuronView OldView,
        float[] RetainedRow,
        NeuronView Current
    );

    private static void AssertWeightViews<StorageElement>(NeuronView view)
        where StorageElement : unmanaged
    {
        NeuronWeightViews<StorageElement> weights = view.TypedWeights<StorageElement>();
        Assert.True(MemoryMarshal.TryGetArray(weights.UpRow, out ArraySegment<StorageElement> up));
        Assert.True(MemoryMarshal.TryGetArray(weights.GateRow, out ArraySegment<StorageElement> gate));
        Assert.Same(view.Binding.Up.GetStorageArray<StorageElement>(), up.Array);
        Assert.Same(view.Binding.Gate.GetStorageArray<StorageElement>(), gate.Array);
        Assert.Equal((int)view.Binding.Up.Shape[1], up.Count);
        Assert.Equal((int)view.Binding.Down.Shape[0], weights.DownColumn.Count);
        Assert.Equal(
            view.Binding.Down.ReadValue<StorageElement>([2, (ulong)view.Neuron.IntermediateIndex]),
            weights.DownColumn[2]
        );
    }
}
