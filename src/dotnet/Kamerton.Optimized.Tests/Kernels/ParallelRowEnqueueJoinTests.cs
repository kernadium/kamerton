using System;
using System.Threading;
using Kamerton.Optimized.Kernels;
using Xunit;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Enqueue failures cannot release callbacks while an already-started partition still uses them.</summary>
public sealed class ParallelRowEnqueueJoinTests
{
    // Derived: these waits bound test deadlocks; they are not engine timing or performance requirements.
    private static readonly TimeSpan DeadlockLimit = TimeSpan.FromSeconds(5);
    private static readonly TimeSpan PrematureReturnWindow = TimeSpan.FromMilliseconds(50);

    /// <summary>A failed second enqueue must still join the worker started by its first enqueue.</summary>
    [Fact]
    public void ShouldJoinStartedWorkerWhenALaterEnqueueThrows()
    {
        // Given: the first queued partition stays inside its row callback while the next offer throws.
        CancellationToken cancellationToken = TestContext.Current.CancellationToken;
        using ManualResetEventSlim workerEntered = new();
        using ManualResetEventSlim releaseWorker = new();
        using ManualResetEventSlim enqueueFailed = new();
        using ManualResetEventSlim callerReturned = new();
        InvalidOperationException expected = new("second enqueue rejected");
        Thread? worker = null;
        int offers = 0;
        bool Schedule(IThreadPoolWorkItem work)
        {
            if (++offers != 1)
            {
                enqueueFailed.Set();
                throw expected;
            }
            worker = new Thread(work.Execute) { IsBackground = true };
            worker.Start();
            Assert.True(workerEntered.Wait(DeadlockLimit, cancellationToken));
            return true;
        }
        PreparedRowExecution prepared = new(11, 4, Schedule);
        int[] visits = new int[11];
        void Visit(int row)
        {
            Interlocked.Increment(ref visits[row]);
            if (row != 2)
                return; // Derived: floor(11/4) is the first row of the first pool partition.
            workerEntered.Set();
            Assert.True(releaseWorker.Wait(DeadlockLimit, cancellationToken));
        }
        Exception? observed = null;
        Thread caller = new(() =>
        {
            try
            {
                prepared.Run(Visit);
            }
            catch (Exception error)
            {
                observed = error;
            }
            finally
            {
                callerReturned.Set();
            }
        })
        {
            IsBackground = true,
        };
        // When: the enqueue has failed, but the already-started worker has not been released.
        caller.Start();
        try
        {
            Assert.True(enqueueFailed.Wait(DeadlockLimit, cancellationToken));
            Assert.False(callerReturned.Wait(PrematureReturnWindow, cancellationToken));
        }
        finally
        {
            releaseWorker.Set();
            Assert.True(caller.Join(DeadlockLimit));
            Assert.NotNull(worker);
            Assert.True(worker.Join(DeadlockLimit));
        }
        // Then: the original enqueue exception appears only after all callbacks finish, and the owner is released.
        Assert.Same(expected, observed);
        Assert.All(visits, count => Assert.Equal(1, count));
        DeferredRowWorkQueue.AssertIdle(prepared);
    }
}
