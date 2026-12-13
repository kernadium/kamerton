using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.Optimized.Tests.Graph;
using Xunit;
using static Kamerton.Optimized.Tests.Executions.OptimizedExecutionTestContext;

namespace Kamerton.Optimized.Tests.Executions;

/// <summary>Public storage capture and native configuration refusal cannot bypass existing core admission.</summary>
public sealed class OptimizedExecutionAdmissionTests
{
    /// <summary>
    /// Verifies the separately compilable ordinary consumer reaches actual graph and training execution.
    /// </summary>
    [Fact]
    public void ShouldExecuteOrdinaryConsumerWhenOnlyPublicApiIsUsed()
    {
        // Given: A consumer source with no reference to internal configuration, storage, graph or optimizer APIs.
        Func<OptimizedExecutionStepResult<float>> run = OptimizedExecutionPublicConsumer.Run;

        // When: The documented public API initializes, forwards, reverses and trains.
        OptimizedExecutionStepResult<float> result = run();

        // Then: Real numerical output and the first jointly adopted generation are returned.
        Assert.True(float.IsFinite(result.Backward.Loss));
        Assert.Equal(2UL, result.Snapshot.UpdateCount);
        Assert.NotEmpty(result.Backward.Gradients);
    }

    /// <summary>Verifies explicit storage type, configuration tuple and fp16 refusal remain exact.</summary>
    [Fact]
    public void ShouldRejectMismatchedRoutesWhenNativeExecutionIsCreated()
    {
        // Given: Valid exact fp32 and BF16 configurations plus deliberately mismatching requests.
        Kamerton.Contracts.V1.Configuration.ModelConfiguration model = Model();

        // When: CLR storage and configuration disagree or a tuple is altered.
        Assert.Throws<KernelException>(() =>
            OptimizedExecution.CreateGraph<float>(model, Execution<BFloat16>(), Parameters(model))
        );
        Assert.Throws<KernelException>(() =>
            OptimizedExecution.CreateGraph<BFloat16>(model, Execution<float>(), Parameters(model))
        );
        Assert.Throws<ConfigurationValidationException>(() =>
            OptimizedExecution.CreateGraph<float>(
                model,
                Execution<float>() with
                {
                    StorageDtype = "bf16",
                },
                Parameters(model)
            )
        );

        // Then: The forbidden fp16 execution/storage path also refuses instead of substituting fp32.
        Assert.Throws<KernelException>(() =>
            OptimizedExecution.CreateGraph<Half>(model, Execution<float>(), Parameters(model))
        );
        Assert.Throws<KernelException>(() => new FloatTensor<Half>([Half.One], new TensorShape([1])));
    }

    /// <summary>
    /// Verifies safe public input capture prevents caller mutation from changing retained graph inputs.
    /// </summary>
    [Fact]
    public void ShouldOwnCapturedStorageWhenCallerBuffersChange()
    {
        // Given: Public floating and integer allocations copied from mutable caller buffers.
        float[] values = [1.0F, 2.0F];
        uint[] classes = [1U, 0U];
        FloatTensor<float> tensor = new(values, new TensorShape([1, 2]));
        OwnedTensorStorage<uint> storage = new(classes);

        // When: The original caller buffers are overwritten after capture.
        values[0] = 99.0F;
        classes[0] = 99U;
        TensorViewBinding bound = TensorViewBinding.Create(
            storage,
            TensorViewDescriptor.CreateContiguous(
                new TensorShape([2]),
                storage.Extent,
                storage.Identity,
                ElementDType.Unsigned32
            )
        );

        // Then: Captured values and exact allocation identities remain unchanged.
        Assert.Equal(1.0F, tensor.Values[0]);
        Assert.Equal(1U, storage.Values[0]);
        Assert.Equal(storage.Identity, bound.Descriptor.StorageIdentity);
        Assert.Same(tensor, TensorViewBinding.Create(tensor).BindDirectBinary32("public capture test"));
    }

    /// <summary>Verifies explicit strided input cannot trigger an undeclared native materialization.</summary>
    [Fact]
    public void ShouldRejectUnsupportedViewWhenNativeForwardReceivesStridedStorage()
    {
        // Given: A matching immutable allocation but a transposed non-contiguous view descriptor.
        OptimizedExecution<float> execution = OptimizedExecution.CreateGraph<float>(
            Model(),
            Execution<float>(),
            Parameters(Model())
        );
        OwnedTensorStorage<float> storage = new(OptimizedGraphKnownAnswerData.Input);
        TensorViewDescriptor descriptor = new(
            new TensorShape([2, 2]),
            [1, 2],
            0,
            storage.Extent,
            storage.Identity,
            [1, 0],
            new NormalizedLayoutTransform([1, 0], [1, 1]),
            ElementDType.Binary32
        );

        // When: Native execution receives the explicit non-contiguous descriptor.
        KernelException error = Assert.Throws<KernelException>(() =>
            execution.Forward(
                Workload(TensorViewBinding.Create(storage, descriptor), false),
                TensorViewBinding.Create(storage, descriptor),
                "strided",
                ForwardTarget(TensorViewBinding.Create(storage, descriptor), false),
                retainActivationCache: true
            )
        );

        // Then: The existing no-materialization refusal is retained.
        Assert.Equal("unsupported_view_or_dtype", error.Code);
    }
}
