using System;
using System.IO;
using System.Threading;
using System.Threading.Tasks;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Engine.Graph;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.TensorPack;
using Xunit;
using static Kamerton.Optimized.Tests.NativeCache.OptimizedNativeCachePersistenceTests;

namespace Kamerton.Optimized.Tests.NativeCache;

/// <summary>External cache-stream latency cannot hold the native graph's numerical operation lock.</summary>
public sealed class OptimizedNativeCacheReadLockTests
{
    /// <summary>
    /// Only fresh authority allocation/publication is serialized; a paused authenticated read is private.
    /// </summary>
    [Fact]
    public async Task ShouldAllowGraphWorkWhenPrivateCacheSourceReadIsPaused()
    {
        // Given: A saved native cache and a consumer whose source stream pauses before delivering bytes.
        ConfigurationRecord configuration = OptimizedNativeCachePersistenceTests.Configuration(false, false, false);
        WorkloadConfiguration workload = configuration.WorkloadConfiguration!;
        OptimizedGraphEngine<float> producer = Engine<float>(configuration);
        OptimizedGraphEngine<float> consumer = Engine<float>(configuration);
        byte[] bytes = Save(
            producer,
            configuration,
            producer.Forward(workload, View<float>([3, 4, 2, -1]), "native").ActivationCache
        );
        using ManualResetEventSlim resume = new(false);
        TaskCompletionSource paused = new(TaskCreationOptions.RunContinuationsAsynchronously);
        using PausedCacheSource source = new(bytes, paused, resume);
        Task<OptimizedActivationCache<float>> restoring = Task.Run(() =>
            consumer.RestoreActivationCache(
                workload,
                source,
                (ulong)bytes.Length,
                TensorPackCodec.HashTensorPack(bytes),
                "native"
            )
        );

        // When: Another real native graph operation runs while the restore is blocked on caller-owned I/O.
        try
        {
            await paused.Task.WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken);
            OptimizedGraphForwardResult<float> concurrent = await Task.Run(
                    () => consumer.Forward(workload, View<float>([3, 4, 2, -1]), "concurrent"),
                    TestContext.Current.CancellationToken
                )
                .WaitAsync(TimeSpan.FromSeconds(5), TestContext.Current.CancellationToken);
            Assert.NotNull(concurrent.ActivationCache);
        }
        finally
        {
            resume.Set();
            await restoring.WaitAsync(TimeSpan.FromSeconds(10), TestContext.Current.CancellationToken);
        }

        // Then: Complete authentication publishes one usable authority only after the source resumes.
        OptimizedActivationCache<float> restored = await restoring;
        OptimizedGraphBackwardResult<float> backward = consumer.Backward(
            workload,
            restored,
            View<float>([0, 0, 0, 0]),
            "native"
        );
        Assert.True(float.IsFinite(backward.Loss.Values[0]));
        Assert.Throws<KernelException>(() =>
            consumer.Backward(workload, restored, View<float>([0, 0, 0, 0]), "native")
        );
    }
}

file sealed class PausedCacheSource(byte[] bytes, TaskCompletionSource paused, ManualResetEventSlim resume)
    : MemoryStream(bytes, writable: false)
{
    private int entered;

    public override int Read(Span<byte> buffer)
    {
        PauseOnce();
        return base.Read(buffer);
    }

    public override int Read(byte[] buffer, int offset, int count)
    {
        PauseOnce();
        return base.Read(buffer, offset, count);
    }

    private void PauseOnce()
    {
        if (Interlocked.Exchange(ref entered, 1) == 0)
        {
            paused.SetResult();
            if (!resume.Wait(TimeSpan.FromSeconds(10)))
            {
                throw new TimeoutException("Test cache source was not resumed.");
            }
        }
    }
}
