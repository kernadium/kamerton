using System;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner.Executions;
using Xunit;
using static Kamerton.Optimized.Tests.Graph.OptimizedGraphTestContext;
using static Kamerton.Optimized.Tests.Kernels.OptimizedKernelTestContext;
using OptimizedActivationCache = Kamerton.Optimized.Engine.OptimizedActivationCache<float>;
using OptimizedGraphBackwardResult = Kamerton.Optimized.Engine.Graph.OptimizedGraphBackwardResult<float>;
using OptimizedGraphEngine = Kamerton.Optimized.Engine.Graph.OptimizedGraphEngine<float>;

namespace Kamerton.Optimized.Tests.Graph;

/// <summary>Verifies dotnet_optimized's most-recent, generation-bound activation-cache lifecycle.</summary>
public sealed class OptimizedGraphCacheTests
{
    /// <summary>Verifies a failed target validation does not consume reverse authority.</summary>
    [Fact]
    public void ShouldPreserveCacheWhenBackwardTargetIsInvalid()
    {
        // Given: One current cache and a target with the wrong shape.
        ConfigurationRecord configuration = CreateConfiguration(rmsEpsilon: 3.5);
        OptimizedGraphEngine engine = CreateGraphEngine(configuration);
        OptimizedActivationCache cache = engine
            .Forward(Workload(), ContiguousView([3, 4], [1, 2]), "batch_0001")
            .ActivationCache;

        // When: The first backward attempt fails before producing a result.
        KernelException error = Assert.Throws<KernelException>(() =>
            engine.Backward(Workload(), cache, ContiguousView([0], [1]), "batch_0001")
        );

        // Then: The shape refusal is stable and the same cache can still complete atomically.
        Assert.Equal(KernelException.ShapeMismatch, error.Code);
        OptimizedGraphBackwardResult completed = engine.Backward(
            Workload(),
            cache,
            ContiguousView([0, 0], [1, 2]),
            "batch_0001"
        );
        Assert.Equal(0.78125F, completed.Loss.Values[0]);
    }

    /// <summary>Public-result preparation failure cannot publish or consume graph authority.</summary>
    [Theory]
    [InlineData(false, Label = "forward-result-projection")]
    [InlineData(true, Label = "backward-result-projection")]
    public void ShouldPreserveCurrentAuthorityWhenNativeResultProjectionFails(bool backward)
    {
        // Given: One public forward wrapper over a current cache and a deliberate result-preparation failure.
        OptimizedGraphEngine engine = CreateGraphEngine(CreateConfiguration(rmsEpsilon: 3.5));
        TensorViewBinding input = ContiguousView([3, 4], [1, 2]);
        TensorViewBinding target = ContiguousView([0, 0], [1, 2]);
        OptimizedExecutionForwardResult<float> forward = engine.Forward(
            Workload(),
            input,
            "retained",
            static result => new OptimizedExecutionForwardResult<float>(
                result.Output,
                result.ActivationCache,
                result.ActivationCache.Scope.ParameterGenerationId,
                result.ActivationCache.Scope.BatchIdentity,
                null
            )
        );
        InvalidOperationException failure = new("Deliberate native result projection failure.");

        // When: The same internal projector used by native execution fails after preparing a real public result.
        InvalidOperationException error = backward
            ? Assert.Throws<InvalidOperationException>(() =>
                engine.Backward<OptimizedExecutionBackwardResult<float>>(
                    Workload(),
                    forward.ActivationCache!,
                    target,
                    "retained",
                    result =>
                    {
                        _ = new OptimizedExecutionBackwardResult<float>(result, engine.Parameters);
                        throw failure;
                    }
                )
            )
            : Assert.Throws<InvalidOperationException>(() =>
                engine.Forward<OptimizedExecutionForwardResult<float>>(Workload(), input, "unpublished", result =>
                {
                    _ = new OptimizedExecutionForwardResult<float>(
                        result.Output,
                        result.ActivationCache,
                        result.ActivationCache.Scope.ParameterGenerationId,
                        result.ActivationCache.Scope.BatchIdentity,
                        null
                    );
                    throw failure;
                })
            );

        // Then: The original exception survives and the earlier cache can still complete exactly once.
        Assert.Same(failure, error);
        OptimizedExecutionBackwardResult<float> completed = engine.Backward(
            Workload(),
            forward.ActivationCache!,
            target,
            "retained",
            result => new OptimizedExecutionBackwardResult<float>(result, engine.Parameters)
        );
        Assert.Equal(0.78125F, completed.Loss);
        Assert.Equal(engine.Parameters.Count, completed.Gradients.Count);
        Assert.Equal(
            KernelException.StaleOrMissingCache,
            Assert
                .Throws<KernelException>(() =>
                    engine.Backward(Workload(), forward.ActivationCache!, target, "retained")
                )
                .Code
        );
    }

    /// <summary>Verifies batch mismatch and successful replay both fail closed.</summary>
    [Fact]
    public void ShouldRejectWhenBatchDiffersOrCacheWasConsumed()
    {
        // Given: One current cache owned by batch one.
        ConfigurationRecord configuration = CreateConfiguration(rmsEpsilon: 3.5);
        OptimizedGraphEngine engine = CreateGraphEngine(configuration);
        OptimizedActivationCache cache = engine
            .Forward(Workload(), ContiguousView([3, 4], [1, 2]), "batch_0001")
            .ActivationCache;

        // When: A foreign batch attempts backward before the correct batch completes it.
        KernelException mismatch = Assert.Throws<KernelException>(() =>
            engine.Backward(Workload(), cache, ContiguousView([0, 0], [1, 2]), "batch_0002")
        );
        _ = engine.Backward(Workload(), cache, ContiguousView([0, 0], [1, 2]), "batch_0001");
        KernelException replay = Assert.Throws<KernelException>(() =>
            engine.Backward(Workload(), cache, ContiguousView([0, 0], [1, 2]), "batch_0001")
        );

        // Then: Both identity violations use the stable cache refusal.
        Assert.Equal(KernelException.StaleOrMissingCache, mismatch.Code);
        Assert.Equal(KernelException.StaleOrMissingCache, replay.Code);
    }

    /// <summary>Verifies a later forward invalidates an older live cache.</summary>
    [Fact]
    public void ShouldRejectOlderCacheWhenNewForwardBecomesMostRecent()
    {
        // Given: Two successive forward operations on the same engine.
        ConfigurationRecord configuration = CreateConfiguration(rmsEpsilon: 3.5);
        OptimizedGraphEngine engine = CreateGraphEngine(configuration);
        OptimizedActivationCache older = engine
            .Forward(Workload(), ContiguousView([3, 4], [1, 2]), "batch_0001")
            .ActivationCache;
        OptimizedActivationCache current = engine
            .Forward(Workload(), ContiguousView([4, 3], [1, 2]), "batch_0002")
            .ActivationCache;

        // When: Backward receives the superseded authority.
        KernelException error = Assert.Throws<KernelException>(() =>
            engine.Backward(Workload(), older, ContiguousView([0, 0], [1, 2]), "batch_0001")
        );

        // Then: The old cache is stale while the current cache remains usable.
        Assert.Equal(KernelException.StaleOrMissingCache, error.Code);
        Assert.NotNull(engine.Backward(Workload(), current, ContiguousView([0, 0], [1, 2]), "batch_0002"));
    }
}
