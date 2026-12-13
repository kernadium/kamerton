using System;
using System.Linq;
using System.Numerics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.BFloat16Route;
using Kamerton.Optimized.Tests.Graph;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>Ordinary caller destinations preserve ownership, generation and independent known answers.</summary>
public sealed class OptimizedPreparedPredictionTests
{
    /// <summary>Parallel row bindings must cover every stored value, including SIMD tails.</summary>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public void ShouldMatchOwningBytesWhenParallelPreparedRowsHaveTails(bool bfloat16)
    {
        // Given: two parallel workers and rows whose widths leave a SIMD tail.
        // When: prepared prediction writes to a caller-owned buffer in the selected precision.
        // Then: every output byte matches the ordinary prediction, including the tail.
        if (bfloat16)
            VerifyParallelPreparedBytes<BFloat16>();
        else
            VerifyParallelPreparedBytes<float>();
    }

    private static void VerifyParallelPreparedBytes<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        const int BatchSize = 32;
        const int Workers = 2;
        ModelConfiguration model = new(7, 129, 257, 2, 5, false, 1e-5);
        Assert.Equal(Workers, ParallelRowExecution.EffectiveElementwiseDegree(BatchSize, model.ModelWidth, Workers));
        Assert.Equal(
            Workers,
            ParallelRowExecution.EffectiveElementwiseDegree(BatchSize, model.IntermediateWidth, Workers)
        );
        var parameters = Parameters(model, hybrid: true);
        // The identity fixture leaves the block weights zero; populate them so stale gate rows change the head.
        foreach (var (name, tensor) in parameters.ToArray())
        {
            if (name.EndsWith(".weight", StringComparison.Ordinal))
            {
                float[] weights =
                [
                    .. Enumerable.Range(0, tensor.Values.Length).Select(index => ((index % 23) - 11) / 128.0F),
                ];
                parameters[name] = new FloatTensor<float>(weights, tensor.Shape);
            }
        }
        OptimizedExecution<TStorage> owner = OptimizedExecution.CreateGraph<TStorage>(
            model,
            Execution<TStorage>(),
            parameters
        );
        float[] values =
        [
            .. Enumerable.Range(0, BatchSize * model.InputWidth).Select(index => ((index % 17) - 8) * 0.0625F),
        ];
        TensorViewBinding input = View<TStorage>(values, BatchSize, (ulong)model.InputWidth);
        WorkloadConfiguration workload = new(BatchSize, null);
        TStorage[] expected = owner.Predict(workload, input, "owned").Values.ToArray();
        using OptimizedPreparedPrediction<TStorage> prepared = owner.PreparePrediction(workload, Workers);
        // Unwritten scratch is an error even when its old zero happens to give the expected output.
        foreach (var block in prepared.Workspace!.Blocks)
        {
            block.Gated.Values.Span.Fill(TStorage.NaN);
            block.Residual.Values.Span.Fill(TStorage.NaN);
        }
        TStorage[] actual = new TStorage[BatchSize * model.OutputWidth];
        Array.Fill(actual, TStorage.NaN);
        prepared.PredictInto(input, BatchIdentity.Parse("prepared"), actual);
        Assert.Equal(
            MemoryMarshal.AsBytes(expected.AsSpan()).ToArray(),
            MemoryMarshal.AsBytes(actual.AsSpan()).ToArray()
        );
    }

    /// <summary>Known-answer bytes are independent of both changed execution wrappers.</summary>
    [Theory]
    [InlineData(false, Label = "bias-free")]
    [InlineData(true, Label = "biased")]
    public void ShouldMatchIndependentBFloat16WordsWhenPublicPreparedConsumerRuns(bool outputBias)
    {
        // Given: the independent two-block BF16 fixture, not an answer from owning Predict.
        ModelConfiguration model = Model(outputBias);
        OptimizedExecution<BFloat16> owner = OptimizedExecution.CreateGraph<BFloat16>(
            model,
            Execution<BFloat16>(),
            Parameters(model)
        );
        BFloat16[] output = new BFloat16[4];
        TensorViewBinding input = View<BFloat16>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        // When: a consumer compiled separately without friend access invokes the public API.
        OptimizedExecutionPublicConsumer.PredictInto(owner, new(2, null), input, output);
        // Then: every stored word matches the existing independent canonical data.
        uint[] expected = BFloat16GraphKnownAnswerData.Get(LossIdentity.MeanSquaredError, outputBias).Output;
        Assert.Equal(
            expected.Select(word => checked((ushort)(word >> 16))),
            output.Select(BitConverter.BFloat16ToUInt16Bits)
        );
        Assert.NotEqual(BitConverter.BFloat16ToUInt16Bits(output[0]), BitConverter.BFloat16ToUInt16Bits(BFloat16.Zero));
    }

    /// <summary>Owned results and old caller destinations cannot become recycled private scratch.</summary>
    [Theory]
    [InlineData(false, Label = "fp32")]
    [InlineData(true, Label = "bf16")]
    public void ShouldPreserveEarlierOutputsWhenPreparedPredictionRepeatsOrRefuses(bool bfloat16)
    {
        // Given: one of the two shared storage routes.
        Action verification = bfloat16 ? VerifyOutputOwnership<BFloat16> : VerifyOutputOwnership<float>;

        // When: the route exercises repeated ordinary ownership, refusals and a prediction after them.
        Exception? failure = Record.Exception(verification);

        // Then: the helper's checks of owning and caller data, scratch reuse and refusal isolation all hold.
        Assert.Null(failure);
    }

    private static void VerifyOutputOwnership<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ModelConfiguration model = Model();
        OptimizedExecution<TStorage> owner = OptimizedExecution.CreateGraph<TStorage>(
            model,
            Execution<TStorage>(),
            Parameters(model)
        );
        TensorViewBinding firstInput = View<TStorage>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        TensorViewBinding otherInput = View<TStorage>([0.1F, 0.25F, -0.75F, 0.5F], 2, 2);
        WorkloadConfiguration workload = new(2, null);
        FloatTensor<TStorage> owning = owner.Predict(workload, firstInput, "owned");
        TStorage[] expected = owning.Values.ToArray();
        using OptimizedPreparedPrediction<TStorage> prepared = owner.PreparePrediction(workload);
        OptimizedPredictionWorkspace<TStorage> workspace = prepared.Workspace!;
        object storage = workspace.Output.Tensor.StorageIdentity;
        object binding = workspace.Blocks[0].Up.Binding;
        TStorage[] first = new TStorage[4];
        TStorage[] second = new TStorage[4];
        prepared.PredictInto(firstInput, BatchIdentity.Parse("first"), first);
        prepared.PredictInto(otherInput, BatchIdentity.Parse("other"), second);
        Assert.Equal(expected, owning.Values.ToArray());
        Assert.Equal(expected, first);
        Assert.NotEqual(first, second);
        Assert.Same(workspace, prepared.Workspace);
        Assert.Same(storage, prepared.Workspace!.Output.Tensor.StorageIdentity);
        Assert.Same(binding, prepared.Workspace.Blocks[0].Up.Binding);
        TStorage[] before = [.. second];
        Assert.Throws<KernelException>(() =>
            prepared.PredictInto(View<TStorage>([1], 1, 1), BatchIdentity.Parse("bad-shape"), second)
        );
        Assert.Equal(before, second);
        Assert.Throws<KernelException>(() =>
            prepared.PredictInto(firstInput, BatchIdentity.Parse("bad-destination"), new TStorage[3])
        );
        float large =
            typeof(TStorage) == typeof(float) ? float.MaxValue / 4.0F : BitConverter.UInt32BitsToSingle(0x7F7F0000U);
        TensorViewBinding overflowing = View<TStorage>([large, large, 1.0F, 1.0F], 2, 2);
        KernelException overflow = Assert.Throws<KernelException>(() =>
            prepared.PredictInto(overflowing, BatchIdentity.Parse("arithmetic-overflow"), second)
        );
        Assert.Equal(KernelException.NonFinite, overflow.Code);
        Assert.Equal(before, second);
        prepared.PredictInto(firstInput, BatchIdentity.Parse("after-refusal"), second);
        Assert.Equal(expected, second);
    }

    /// <summary>Equal labels do not authorize use after the actual bound graph was replaced.</summary>
    [Fact]
    public void ShouldRefuseStaleOwnerWhenSameWeightsReplaceItsGraph()
    {
        // Given: re-adopting identical bytes preserves the generation label but replaces the graph object.
        ModelConfiguration model = Model();
        OptimizedExecution<BFloat16> owner = OptimizedExecution.CreateGraph<BFloat16>(
            model,
            Execution<BFloat16>(),
            Parameters(model)
        );
        using OptimizedPreparedPrediction<BFloat16> prepared = owner.PreparePrediction(new(2, null));
        var generation = owner.Snapshot.ParameterGenerationId;
        owner.AdoptGraphWeights(owner.Snapshot.Parameters);
        Assert.Equal(generation, owner.Snapshot.ParameterGenerationId);
        BFloat16[] output = [BFloat16.One, BFloat16.One, BFloat16.One, BFloat16.One];

        // When: the prepared owner predicts against the replaced graph.
        Assert.Throws<InvalidOperationException>(() =>
            prepared.PredictInto(
                View<BFloat16>(OptimizedGraphKnownAnswerData.Input, 2, 2),
                BatchIdentity.Parse("stale"),
                output
            )
        );

        // Then: the stale identity refused before any destination mutation.
        Assert.All(output, value => Assert.Equal(BFloat16.One, value));
    }

    /// <summary>Separate prepared owners may share immutable weights, never mutable outputs.</summary>
    [Fact]
    public async Task ShouldKeepSeparateScratchWhenPreparedOwnersRunConcurrently()
    {
        // Given: two independently prepared workspaces attached to the same serialized public execution.
        ModelConfiguration model = Model();
        OptimizedExecution<BFloat16> owner = OptimizedExecution.CreateGraph<BFloat16>(
            model,
            Execution<BFloat16>(),
            Parameters(model)
        );
        using OptimizedPreparedPrediction<BFloat16> first = owner.PreparePrediction(new(2, null));
        using OptimizedPreparedPrediction<BFloat16> second = owner.PreparePrediction(new(2, null));
        BFloat16[] firstOutput = new BFloat16[4];
        BFloat16[] secondOutput = new BFloat16[4];
        TensorViewBinding input = View<BFloat16>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        // When: normal callers race; the existing execution lock still serializes numerical work.
        await Task.WhenAll(
            Task.Run(
                () => first.PredictInto(input, BatchIdentity.Parse("first"), firstOutput),
                TestContext.Current.CancellationToken
            ),
            Task.Run(
                () => second.PredictInto(input, BatchIdentity.Parse("second"), secondOutput),
                TestContext.Current.CancellationToken
            )
        );
        // Then: exact data agrees but mutable storage and disposed ownership remain independent.
        Assert.Equal(firstOutput, secondOutput);
        Assert.NotSame(first.Workspace!.Output.Tensor.StorageIdentity, second.Workspace!.Output.Tensor.StorageIdentity);
        first.Dispose();
        Assert.Null(first.Workspace);
        Assert.Throws<ObjectDisposedException>(() =>
            first.PredictInto(input, BatchIdentity.Parse("closed"), firstOutput)
        );
        second.PredictInto(input, BatchIdentity.Parse("still-live"), secondOutput);
        Assert.Equal(firstOutput, secondOutput);
    }

    /// <summary>Caller destination memory cannot alias the immutable input observed by the graph.</summary>
    [Fact]
    public void ShouldRejectOverlapWhenDestinationAliasesBoundInput()
    {
        // Given: an intentionally forged writable span over an otherwise immutable input tensor.
        ModelConfiguration model = Model();
        OptimizedExecution<BFloat16> owner = OptimizedExecution.CreateGraph<BFloat16>(
            model,
            Execution<BFloat16>(),
            Parameters(model)
        );
        using OptimizedPreparedPrediction<BFloat16> prepared = owner.PreparePrediction(new(2, null));
        TensorViewBinding input = View<BFloat16>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        FloatTensor<BFloat16> tensor = input.BindDirect<BFloat16>("Test-only alias");
        BFloat16[] before = tensor.Values.ToArray();
        FloatTensor<float> primary = owner.Snapshot.Parameters["input_projection.weight"];
        float[] primaryBefore = primary.Values.ToArray();

        // When: the destination aliases the input, and then the primary weights.
        Assert.Throws<ArgumentException>(() =>
            prepared.PredictInto(
                input,
                BatchIdentity.Parse("overlap"),
                MemoryMarshal.CreateSpan(ref MemoryMarshal.GetReference(tensor.Values), tensor.Values.Length)
            )
        );
        Assert.Throws<ArgumentException>(() =>
            prepared.PredictInto(
                input,
                BatchIdentity.Parse("primary-overlap"),
                MemoryMarshal.CreateSpan(
                    ref MemoryMarshal.GetReference(MemoryMarshal.Cast<float, BFloat16>(primary.Values)),
                    4
                )
            )
        );

        // Then: refusal precedes execution and publication, and leaves the input and the weights intact.
        Assert.Equal(before, tensor.Values.ToArray());
        Assert.Equal(primaryBefore, primary.Values.ToArray());
    }

    /// <summary>Disposal uses the same execution lock that encloses joined graph work.</summary>
    [Fact]
    public async Task ShouldWaitForExecutionLockWhenPreparedOwnerIsDisposed()
    {
        // Given: the actual operation lock is held, as it is throughout prediction and worker joining.
        ModelConfiguration model = Model();
        OptimizedExecution<BFloat16> owner = OptimizedExecution.CreateGraph<BFloat16>(
            model,
            Execution<BFloat16>(),
            Parameters(model)
        );
        using OptimizedPreparedPrediction<BFloat16> prepared = owner.PreparePrediction(new(2, null));
        Lock operation = (Lock)
            typeof(OptimizedExecution<BFloat16>)
                .GetField("operationLock", BindingFlags.Instance | BindingFlags.NonPublic)!
                .GetValue(owner)!;
        using ManualResetEventSlim started = new();
        Task dispose;
        using (operation.EnterScope())
        {
            // When: another ordinary caller asks to dispose while that lock is held.
            dispose = Task.Run(
                () =>
                {
                    started.Set();
                    prepared.Dispose();
                },
                TestContext.Current.CancellationToken
            );
            Assert.True(started.Wait(TimeSpan.FromSeconds(5), TestContext.Current.CancellationToken));
            Assert.False(dispose.IsCompleted);
            Assert.NotNull(prepared.Workspace);
        }
        await dispose;
        // Then: scratch is released only after the enclosing operation can have joined.
        Assert.Null(prepared.Workspace);
    }

    /// <summary>Retained backward authority and the production execution witness survive prepared inference.</summary>
    [Fact]
    public void ShouldPreserveCacheAndRejectReuseWhenPreparedPredictionRunsBetweenPhases()
    {
        // Given: an actual retained forward and matching backward plus an ordinary prepared owner.
        ModelConfiguration model = Model();
        OptimizedExecution<BFloat16> owner = OptimizedExecution.CreateGraph<BFloat16>(
            model,
            Execution<BFloat16>(),
            Parameters(model)
        );
        TensorViewBinding input = View<BFloat16>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        var forward = owner.Forward(
            Workload(input),
            input,
            "retained",
            Target<BFloat16>(false),
            retainActivationCache: true
        );
        using OptimizedPreparedPrediction<BFloat16> prepared = owner.PreparePrediction(new(2, null));
        BFloat16[] output = new BFloat16[4];
        prepared.PredictInto(input, BatchIdentity.Parse("prediction"), output);
        // When: a planted cached result skips all graph projections.
        prepared.Engine!.InjectPredictionOutputReuseOnce(new FloatTensor<BFloat16>(output, new TensorShape([2, 2])));
        Assert.Throws<InvalidOperationException>(() =>
            prepared.PredictInto(input, BatchIdentity.Parse("skipped"), output)
        );
        // Then: prior reverse authority remains genuine and consumes exactly once.
        Assert.NotNull(owner.Backward(Workload(input), forward, Target<BFloat16>(false), "retained"));
        Assert.Equal(
            KernelException.StaleOrMissingCache,
            Assert
                .Throws<KernelException>(() =>
                    owner.Backward(Workload(input), forward, Target<BFloat16>(false), "retained")
                )
                .Code
        );
    }
}
