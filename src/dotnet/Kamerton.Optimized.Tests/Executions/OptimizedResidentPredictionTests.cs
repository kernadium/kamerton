using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;
using System.Reflection;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.RunnerSupport;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>Exercise the existing graph-only owner without inventing a second inference owner.</summary>
public sealed class OptimizedResidentPredictionTests
{
    private const BindingFlags PrivateInstance = BindingFlags.Instance | BindingFlags.NonPublic;

    /// <summary>Capability affirmation comes from real owner execution and refuses a planted cached return.</summary>
    [Fact]
    public void ShouldRefuseResidentAffirmationWhenNativePredictionWorkIsSkipped()
    {
        // Given: Actual graph weights and two distinct ordinary library inputs.
        ModelConfiguration model = Model(outputBias: false);
        OptimizedExecution<float> owner = OptimizedExecution.CreateGraph<float>(
            model,
            Execution<float>(),
            Parameters(model)
        );
        WorkloadConfiguration workload = new(2, null);
        TensorViewBinding[] inputs =
        [
            View<float>([0.25F, -0.5F, 0.75F, 0.125F], 2, 2),
            View<float>([-0.25F, 0.5F, 0.125F, 0.75F], 2, 2),
        ];
        owner.ObserveResidentForwardSequence(workload, inputs);
        FloatTensor<float> cached = owner.Predict(workload, inputs[0], "cached-probe-output");
        // When: The same native seam used by production prediction reuses bytes without work.
        ((OptimizedGraphEngine<float>)Graph(owner)).InjectPredictionOutputReuseOnce(cached);
        // Then: No implemented affirmation survives the real projection witness failure.
        InvalidOperationException failure = Assert.Throws<InvalidOperationException>(() =>
            owner.ObserveResidentForwardSequence(workload, inputs)
        );
        Assert.Contains("every graph projection", failure.Message, StringComparison.Ordinal);
    }

    /// <summary>Explicit external adoption replaces the complete prepared generation atomically.</summary>
    [Fact]
    public void ShouldUseNewPreparedWeightsWhenAnExternalGenerationIsAdopted()
    {
        // Given: One graph-only owner and an independent external training update.
        OptimizedExecution<float> source = Training<float>();
        OptimizedExecution<float> resident = OptimizedExecution.CreateGraph<float>(
            source.ModelConfiguration,
            source.ExecutionConfiguration,
            source.Snapshot.Parameters
        );
        TensorViewBinding input = View<float>([0.25F, -0.5F, 0.75F, 0.125F], 2, 2);
        WorkloadConfiguration workload = new(2, null);
        resident.Predict(workload, input, "original-external-generation");
        object previous = Graph(resident);
        OptimizedExecutionSnapshot previousSnapshot = resident.Snapshot;
        source.TrainStep(Workload(input), input, Target<float>(false), "external-training");
        // When: The newly published full FP32 primary generation is adopted explicitly.
        resident.AdoptGraphWeights(source.Snapshot.Parameters);
        FloatTensor<float> output = resident.Predict(workload, input, "adopted-external-generation");
        // Then: Compute storage was rebuilt and the actual output matches current training weights.
        Assert.NotSame(previous, Graph(resident));
        // Bare graph capture has a content-fingerprint generation, not the
        // external training transaction's independently governed lineage.
        Assert.NotEqual(previousSnapshot.ParameterGenerationId, resident.Snapshot.ParameterGenerationId);
        Assert.Equal(
            source.Predict(workload, input, "independent-current-source").Values.ToArray(),
            output.Values.ToArray()
        );
        Assert.Null(resident.OptimizerConfiguration);
        Assert.Throws<InvalidOperationException>(() => source.AdoptGraphWeights(resident.Snapshot.Parameters));
    }

    /// <summary>Managed training adopts a fresh engine, so prediction cannot use its old compute generation.</summary>
    [Theory]
    [InlineData(false, Label = "fp32-current-training-generation")]
    [InlineData(true, Label = "bf16-reprepared-training-generation")]
    public void ShouldPrepareCurrentGenerationWhenPredictionFollowsTraining(bool bfloat16)
    {
        // Given: The existing public training owner with prepared compute weights.
        // When: Its selected storage route runs real training followed by prediction.
        if (bfloat16)
        {
            VerifyPredictionAfterTraining<BFloat16>();
        }
        else
        {
            VerifyPredictionAfterTraining<float>();
        }
        // Then: The common verification proves new preparation and actual current-weight output.
    }

    private static void VerifyPredictionAfterTraining<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedExecution<TStorage> owner = Training<TStorage>();
        TensorViewBinding input = View<TStorage>([0.25F, -0.5F, 0.75F, 0.125F], 2, 2);
        WorkloadConfiguration prediction = new(2, null);
        owner.Predict(prediction, input, "before-training");
        PropertyInfo current = typeof(OptimizedExecution<TStorage>).GetProperty("CurrentEngine", PrivateInstance)!;
        object previous = current.GetValue(owner)!;
        OptimizedExecutionSnapshot before = owner.Snapshot;
        // When: The owner's own real training method changes its primary generation.
        owner.TrainStep(Workload(input), input, Target<TStorage>(false), "managed-training");
        FloatTensor<TStorage> actual = owner.Predict(prediction, input, "after-training");
        // Then: It automatically uses the newly prepared engine, matching independent adoption.
        Assert.NotEqual(before.ParameterGenerationId, owner.Snapshot.ParameterGenerationId);
        Assert.NotSame(previous, current.GetValue(owner));
        OptimizedExecution<TStorage> control = OptimizedExecution.CreateGraph<TStorage>(
            owner.ModelConfiguration,
            owner.ExecutionConfiguration,
            owner.Snapshot.Parameters
        );
        Assert.Equal(
            control.Predict(prediction, input, "independent-current-weights").Values.ToArray(),
            actual.Values.ToArray()
        );
    }

    /// <summary>The ordinary sequence adapter executes the tail, not only complete input cycles.</summary>
    [Theory]
    [InlineData(7, Label = "one-cycle-plus-three")]
    [InlineData(10, Label = "two-cycles-plus-two")]
    public void ShouldExecuteEveryGraphWhenOrderedInputsEndWithinACycle(int count)
    {
        // Given: One graph-only public owner and four input identities repeated through a partial cycle.
        ModelConfiguration model = Model(outputBias: false);
        OptimizedExecution<float> native = OptimizedExecution.CreateGraph<float>(
            model,
            Execution<float>(),
            Parameters(model)
        );
        TensorViewBinding[] cycle =
        [
            .. Enumerable.Range(0, 4).Select(index => View<float>([(index + 1) * 0.125F, -0.5F, 0.75F, 0.125F], 2, 2)),
        ];
        TensorViewBinding[] inputs = cycle;
        ForwardSequenceInput<TensorViewBinding>[] operands =
        [
            .. inputs.Select((input, index) => new ForwardSequenceInput<TensorViewBinding>(input, "cycle-" + index)),
        ];

        // When: The actual ordinary runner adapter invokes the existing package owner.
        FloatTensor<float> output = RequireForwardWork(
            Graph(native),
            model.BlockCount,
            () =>
                ForwardSequenceExecution.Predict(operands, count, (input, identity) =>
                    native.Predict(new WorkloadConfiguration(2, null), input, identity)
                ),
            count
        );

        // Then: Kernel receipts prove all forwards; the result is the actual last-prefix output.
        FloatTensor<float> expected = native.Predict(
            new WorkloadConfiguration(2, null),
            inputs[(count - 1) % inputs.Length],
            "final-only-control"
        );
        Assert.Equal(expected.Values.ToArray(), output.Values.ToArray());
    }

    /// <summary>The ordinary owner keeps the same weights and executes both complete cycles.</summary>
    [Theory]
    [InlineData(false, Label = "fp32-resident-owner")]
    [InlineData(true, Label = "bf16-resident-owner")]
    public void ShouldRetainOnlyGraphWeightsWhenDistinctInputsRepeatAcrossCycles(bool bfloat16)
    {
        // Given: The existing graph-only native factory, not a training execution.
        // When: Four distinct inputs are evaluated for two complete cycles.
        if (bfloat16)
        {
            VerifyResidentOwner<BFloat16>();
        }
        else
        {
            VerifyResidentOwner<float>();
        }

        // Then: Actual kernel receipts advance, compute storage stays fixed and no training/cache owner appears.
    }

    /// <summary>The work control must fail even if a cached output is otherwise a valid tensor.</summary>
    [Fact]
    public void ShouldRejectOutputReuseWhenNoGraphKernelExecuted()
    {
        // Given: One real output and the existing internal kernel cache-sequence counter.
        ModelConfiguration model = Model(outputBias: false);
        OptimizedExecution<float> native = OptimizedExecution.CreateGraph<float>(
            model,
            Execution<float>(),
            Parameters(model)
        );
        object graph = Graph(native);
        TensorViewBinding input = View<float>([0.25F, -0.5F, 0.75F, 0.125F], 2, 2);
        FloatTensor<float> cached = native.Predict(new WorkloadConfiguration(2, null), input, "original");

        // When: A cached result is planted inside the real graph execution boundary.
        ((OptimizedGraphEngine<float>)graph).InjectPredictionOutputReuseOnce(cached);
        InvalidOperationException failure = Assert.Throws<InvalidOperationException>(() =>
            native.Predict(new WorkloadConfiguration(2, null), input, "planted-cached-return")
        );
        Assert.Contains("every graph projection", failure.Message, StringComparison.Ordinal);

        // Then: The same control accepts a real repeated-input execution, not just a tensor identity.
        Assert.NotNull(
            RequireForwardWork(graph, model.BlockCount, () =>
                native.Predict(new WorkloadConfiguration(2, null), input, "real-repeat")
            )
        );
    }

    private static void VerifyResidentOwner<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ModelConfiguration model = Model(outputBias: false);
        OptimizedExecution<TStorage> native = OptimizedExecution.CreateGraph<TStorage>(
            model,
            Execution<TStorage>(),
            Parameters(model)
        );
        object graph = Graph(native);
        Dictionary<string, TensorViewBinding> compute = ComputeWeights(graph);
        Dictionary<string, TensorViewBinding> original = [with(compute)];
        TensorViewBinding[] inputs =
        [
            View<TStorage>([0.25F, -0.5F, 0.75F, 0.125F], 2, 2),
            View<TStorage>([-0.25F, 0.5F, 0.125F, 0.75F], 2, 2),
            View<TStorage>([0.5F, 0.25F, -0.75F, 0.125F], 2, 2),
            View<TStorage>([-0.5F, -0.25F, 0.75F, 0.125F], 2, 2),
        ];
        List<FloatTensor<TStorage>> outputs = [];
        for (int ordinal = 0; ordinal < 8; ordinal++)
        {
            TensorViewBinding input = inputs[ordinal % inputs.Length];
            FloatTensor<TStorage> output = RequireForwardWork(graph, model.BlockCount, () =>
                native.Predict(new WorkloadConfiguration(2, null), input, "resident-cycle")
            );
            if (ordinal >= inputs.Length)
            {
                Assert.NotSame(outputs[ordinal - inputs.Length], output);
                Assert.Equal(outputs[ordinal - inputs.Length].Values.ToArray(), output.Values.ToArray());
            }

            outputs.Add(output);
        }

        foreach ((string name, TensorViewBinding weight) in original)
        {
            Assert.Same(weight, ComputeWeights(graph)[name]);
        }

        Assert.Null(native.OptimizerConfiguration);
        Assert.Null(native.Snapshot.UpdateCount);
        Assert.Null(typeof(OptimizedExecution<TStorage>).GetField("training", PrivateInstance)!.GetValue(native));
        Assert.Null(typeof(OptimizedExecution<TStorage>).GetField("cohortLayout", PrivateInstance)!.GetValue(native));
        Assert.Null(graph.GetType().GetField("mostRecentActivationCache", PrivateInstance)!.GetValue(graph));
    }

    private static FloatTensor<TStorage> RequireForwardWork<TStorage>(
        object graph,
        int blocks,
        System.Func<FloatTensor<TStorage>> execute,
        int forwardCount = 1
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        object kernels = graph.GetType().GetField("kernels", PrivateInstance)!.GetValue(graph)!;
        FieldInfo sequence = kernels.GetType().GetField("nextCacheSequence", PrivateInstance)!;
        ulong before = (ulong)sequence.GetValue(kernels)!;
        FloatTensor<TStorage> result = execute();
        // Existing RMSNorm/SwiGLU wrapper receipts are assigned after the native arithmetic.
        // These temporary wrapper objects are not retained backward authority or new test counters.
        Assert.Equal(checked((ulong)(((2 * blocks) + 1) * forwardCount)), (ulong)sequence.GetValue(kernels)! - before);
        return result;
    }

    private static object Graph<TStorage>(OptimizedExecution<TStorage> native)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        return typeof(OptimizedExecution<TStorage>).GetProperty("Graph", PrivateInstance)!.GetValue(native)!;
    }

    private static Dictionary<string, TensorViewBinding> ComputeWeights(object graph)
    {
        return (Dictionary<string, TensorViewBinding>)
            graph.GetType().GetField("computeParameters", PrivateInstance)!.GetValue(graph)!;
    }
}
