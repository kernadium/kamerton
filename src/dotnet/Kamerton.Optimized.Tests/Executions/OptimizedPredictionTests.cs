using System.Numerics;
using System.Reflection;
using System.Runtime.InteropServices;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.Graph;
using Kamerton.TestSupport.Execution;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>Prediction shares the typed graph without publishing or retaining backward authority.</summary>
public sealed class OptimizedPredictionTests
{
    /// <summary>
    /// Actual non-friend-compatible consumer calls preserve every forward output bit for both typed routes.
    /// </summary>
    [Theory]
    [MemberData(nameof(ExecutionMatrixData.PredictionParityCases), MemberType = typeof(ExecutionMatrixData))]
    public void ShouldPreserveEveryOutputBitWhenTheNativeConsumerPredicts(
        bool bfloat16,
        bool crossEntropy,
        bool outputBias
    )
    {
        // Given: Existing known-answer primaries for two blocks and the selected loss/head-bias variant.
        // When: The public-only consumer performs forward, prediction, and the matching backward on that typed route.
        if (bfloat16)
        {
            VerifyParity<BFloat16>(crossEntropy, outputBias);
        }
        else
        {
            VerifyParity<float>(crossEntropy, outputBias);
        }

        // Then: The verifier compares exact stored bytes and checks the unchanged cache-producing result.
    }

    /// <summary>
    /// The existing private authority slot remains null or retains the exact same cache across prediction.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-no-authority-publication")]
    [InlineData(true, Label = "bf16-no-authority-publication")]
    public void ShouldPublishNoCacheWhenPredictionRunsOnFreshOrCachedExecution(bool bfloat16)
    {
        // Given: A typed graph engine with its ordinary private backward-authority field, not an added test counter.
        // When: Prediction runs before a first forward and again between that forward and its matching backward.
        if (bfloat16)
        {
            VerifyNoRegistration<BFloat16>();
        }
        else
        {
            VerifyNoRegistration<float>();
        }

        // Then: The verifier observes null then the same existing cache object, and real backward remains usable.
    }

    /// <summary>
    /// Successful and refused predictions cannot change optimizer generations or retained backward authority.
    /// </summary>
    [Theory]
    [InlineData(false, Label = "fp32-native-authority")]
    [InlineData(true, Label = "bf16-native-authority")]
    public void ShouldPreserveStateAndAuthorityWhenPredictionSucceedsOrFails(bool bfloat16)
    {
        // Given: Native training with a retained ordinary forward and a snapshot of the current primary generation.
        // When: Prediction succeeds, then shape and nonfinite input refusals occur before backward and a later update.
        if (bfloat16)
        {
            VerifyNativeAuthority<BFloat16>();
        }
        else
        {
            VerifyNativeAuthority<float>();
        }

        // Then: The verifier pins state/cache preservation and readability of the original typed prediction after
        // update.
    }

    private static void VerifyParity<TStorage>(bool crossEntropy, bool outputBias)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ModelConfiguration model = Model(outputBias);
        OptimizedExecution<TStorage> native = OptimizedExecution.CreateGraph<TStorage>(
            model,
            Execution<TStorage>(),
            Parameters(model)
        );
        (OptimizedExecutionForwardResult<TStorage> forward, FloatTensor<TStorage> prediction) =
            OptimizedExecutionPublicConsumer.PredictAndBackward(
                native,
                View<TStorage>(OptimizedGraphKnownAnswerData.Input, 2, 2),
                Target<TStorage>(crossEntropy)
            );
        AssertBits(forward.Output, prediction);
        Assert.Equal(model.BlockCount, forward.ActivationCache!.Blocks.Count);
        Assert.NotNull(forward.ActivationCache!.FinalActivation);
        Assert.Equal(
            KernelException.StaleOrMissingCache,
            Assert
                .Throws<KernelException>(() =>
                    native.Backward(
                        OptimizedExecutionTestContext.Workload(Target<TStorage>(crossEntropy), crossEntropy),
                        forward,
                        Target<TStorage>(crossEntropy),
                        "native_consumer"
                    )
                )
                .Code
        );
    }

    private static void VerifyNoRegistration<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ConfigurationRecord configuration = ConfigurationValidator.Validate(
            new ConfigurationCandidate(ConfigurationRecord.ContractId, Model(), null, null, Execution<TStorage>())
        );
        OptimizedGraphEngine<TStorage> engine = OptimizedGraphTestContext.CreateGraphEngine<TStorage>(
            configuration,
            OptimizedGraphKnownAnswerData.ParameterValues
        );
        FieldInfo authority = typeof(OptimizedGraphEngine<TStorage>).GetField(
            "mostRecentActivationCache",
            BindingFlags.Instance | BindingFlags.NonPublic
        )!;
        TensorViewBinding input = View<TStorage>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        Assert.Null(authority.GetValue(engine));
        FloatTensor<TStorage> prediction = engine.Predict(
            new Kamerton.Contracts.V1.Configuration.WorkloadConfiguration(
                checked((int)input.Descriptor.Shape[0]),
                null
            ),
            input,
            "fresh-prediction"
        );
        Assert.Null(authority.GetValue(engine));
        OptimizedGraphForwardResult<TStorage> forward = engine.Forward(
            OptimizedExecutionTestContext.Workload(input),
            input,
            "retained"
        );
        Assert.Same(forward.ActivationCache, authority.GetValue(engine));
        AssertBits(
            prediction,
            engine.Predict(
                new Kamerton.Contracts.V1.Configuration.WorkloadConfiguration(
                    checked((int)input.Descriptor.Shape[0]),
                    null
                ),
                input,
                "later-prediction"
            )
        );
        Assert.Same(forward.ActivationCache, authority.GetValue(engine));
        AssertBits(forward.Output, prediction);
        Assert.NotNull(
            engine.Backward(
                OptimizedExecutionTestContext.Workload(input),
                forward.ActivationCache,
                Target<TStorage>(false),
                "retained"
            )
        );
    }

    private static void VerifyNativeAuthority<TStorage>()
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        OptimizedExecution<TStorage> native = Training<TStorage>();
        TensorViewBinding input = View<TStorage>(OptimizedGraphKnownAnswerData.Input, 2, 2);
        OptimizedExecutionSnapshot before = native.Snapshot;
        OptimizedExecutionForwardResult<TStorage> retained = native.Forward(
            OptimizedExecutionTestContext.Workload(input, false),
            input,
            "retained",
            OptimizedExecutionTestContext.ForwardTarget(input, false),
            retainActivationCache: true
        );
        FloatTensor<TStorage> prediction = native.Predict(
            new Kamerton.Contracts.V1.Configuration.WorkloadConfiguration(
                checked((int)input.Descriptor.Shape[0]),
                null
            ),
            input,
            "prediction-only"
        );
        byte[] retainedBytes = MemoryMarshal.AsBytes(prediction.Values).ToArray();
        KernelException shape = Assert.Throws<KernelException>(() =>
            native.Predict(
                new Kamerton.Contracts.V1.Configuration.WorkloadConfiguration(
                    checked((int)View<TStorage>([1.0F], 1, 1).Descriptor.Shape[0]),
                    null
                ),
                View<TStorage>([1.0F], 1, 1),
                "shape"
            )
        );
        TensorViewBinding nonFinite = View<TStorage>([float.NaN, 0.0F, 0.0F, 0.0F], 2, 2);
        KernelException finite = Assert.Throws<KernelException>(() =>
            native.Predict(
                new Kamerton.Contracts.V1.Configuration.WorkloadConfiguration(
                    checked((int)nonFinite.Descriptor.Shape[0]),
                    null
                ),
                nonFinite,
                "non-finite"
            )
        );
        Assert.Equal(KernelException.DimensionMismatch, shape.Code);
        Assert.Equal(KernelException.NonFinite, finite.Code);
        Assert.Equal(before.ParameterGenerationId, native.Snapshot.ParameterGenerationId);
        Assert.Equal(before.UpdateCount, native.Snapshot.UpdateCount);
        Assert.Same(
            before.Parameters["input_projection.weight"],
            native.Snapshot.Parameters["input_projection.weight"]
        );
        Assert.NotNull(
            native.Backward(
                OptimizedExecutionTestContext.Workload(Target<TStorage>(false), false),
                retained,
                Target<TStorage>(false),
                "retained"
            )
        );
        OptimizedExecutionStepResult<TStorage> step = native.TrainStep(
            OptimizedExecutionTestContext.Workload(input),
            input,
            Target<TStorage>(false),
            "later-generation"
        );
        Assert.Equal(1UL, step.Snapshot.UpdateCount);
        AssertBits(retained.Output, prediction);
        Assert.Equal(retainedBytes, MemoryMarshal.AsBytes(prediction.Values).ToArray());
    }

    private static void AssertBits<TStorage>(FloatTensor<TStorage> expected, FloatTensor<TStorage> actual)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        Assert.Equal(expected.Shape, actual.Shape);
        Assert.Equal(MemoryMarshal.AsBytes(expected.Values).ToArray(), MemoryMarshal.AsBytes(actual.Values).ToArray());
    }
}
