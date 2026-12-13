using System;
using System.Threading;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Xunit;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>
/// Scheduling refusal and failure preserve caller progress, joined state and future ticket admission.
/// </summary>
public sealed class ParallelRowEnqueueFailureTests
{
    /// <summary>A refused offer must release its pending flag so a later run can offer that partition again.</summary>
    [Fact]
    public void ShouldKeepCallerProgressWhenEveryPoolOfferIsRejected()
    {
        // Given: no pool ticket is accepted, including offers for partitions seen on a prior run.
        int offers = 0;
        bool Reject(IThreadPoolWorkItem _)
        {
            offers++;
            return false;
        }
        PreparedRowExecution prepared = new(11, 4, Reject);
        int[] visits = new int[11];
        // When: a second run reuses every refused partition.
        prepared.Run(row => visits[row]++);
        prepared.Run(row => visits[row]++);
        // Then: every rejected partition was offered again, and caller stealing completed all rows exactly once.
        Assert.Equal(6, offers);
        Assert.All(visits, count => Assert.Equal(2, count));
        DeferredRowWorkQueue.AssertIdle(prepared);
    }

    /// <summary>
    /// A throwing enqueue leaves accepted tickets bounded and the failed offer available to a later run.
    /// </summary>
    [Fact]
    public void ShouldReleaseFailedOfferWhenEnqueueThrowsBeforeAcceptingTicket()
    {
        // Given: one ticket is accepted before the second offer fails with a recognizable enqueue error.
        DeferredRowWorkQueue queue = new();
        InvalidOperationException expected = new("enqueue refused before acceptance");
        int offers = 0;
        bool fail = true;
        bool Schedule(IThreadPoolWorkItem work)
        {
            if (fail && ++offers == 2)
                throw expected;
            return queue.Schedule(work);
        }
        PreparedRowExecution prepared = new(11, 4, Schedule);
        int[] visits = new int[11];
        // When: the failed run is joined, then a valid run reuses the still-queued and previously failed partitions.
        Assert.Same(expected, Assert.Throws<InvalidOperationException>(() => prepared.Run(row => visits[row]++)));
        DeferredRowWorkQueue.AssertIdle(prepared);
        fail = false;
        prepared.Run(row => visits[row]++);
        queue.Drain();
        // Then: every row completed once per run, no ticket was duplicated and the original enqueue error survived.
        Assert.Equal(3, queue.AcceptedCount);
        Assert.All(visits, count => Assert.Equal(2, count));
        DeferredRowWorkQueue.AssertIdle(prepared);
    }

    /// <summary>
    /// A numerical failure cannot poison pending tickets or preserve a failing callback into the next call.
    /// </summary>
    [Fact]
    public void ShouldReuseDeferredTicketsWhenSeveralLogicalPartitionsFail()
    {
        // Given: a saturated pool and independent failures in the first and last logical partitions.
        DeferredRowWorkQueue queue = new();
        PreparedRowExecution prepared = new(11, 4, queue.Schedule);
        KernelException first = new(KernelException.NonFinite, "row-one");
        KernelException later = new(KernelException.ExtentOverflow, "row-nine");
        // When: deterministic failure selection is followed by a valid call on the same prepared owner.
        Assert.Same(
            first,
            Assert.Throws<KernelException>(() =>
                prepared.Run(row =>
                {
                    if (row == 1)
                        throw first;
                    if (row == 9)
                        throw later;
                })
            )
        );
        int[] visits = new int[11];
        prepared.Run(row => visits[row]++);
        queue.Drain();
        // Then: stale tickets neither repeat the old failures nor skip or duplicate any valid row.
        Assert.All(visits, count => Assert.Equal(1, count));
        Assert.Equal(3, queue.AcceptedCount);
        DeferredRowWorkQueue.AssertIdle(prepared);
    }
}
