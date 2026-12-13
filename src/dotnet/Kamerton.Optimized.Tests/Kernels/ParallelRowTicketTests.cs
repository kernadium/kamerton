using System.Threading;
using Kamerton.Optimized.Kernels;
using Xunit;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Deferred tickets remain bounded while the caller supplies progress independently of the pool.</summary>
public sealed class ParallelRowTicketTests
{
    /// <summary>A pool that cannot start any work must not collect another ticket on every prediction.</summary>
    [Fact]
    public void ShouldBoundPendingTicketsWhenCallerStealsManyConsecutiveRuns()
    {
        // Given: four prepared owners and a saturated pool that retains every accepted ticket.
        DeferredRowWorkQueue queue = new();
        PreparedRowExecution prepared = new(11, 4, queue.Schedule);
        int[] visits = new int[11];
        const int Calls = 1000; // Derived: repeated queue growth would leave 3000 tickets instead of three.
        // When: the caller completes every run without allowing a pool callback to start.
        for (int call = 0; call < Calls; call++)
        {
            prepared.Run(row => visits[row]++);
            Assert.Equal(3, queue.PendingCount);
        }
        queue.Drain();
        // Then: the original three tickets do no extra work after completion, and all rows ran exactly once per call.
        Assert.Equal(3, queue.AcceptedCount);
        Assert.All(visits, count => Assert.Equal(Calls, count));
        Assert.Equal(0, queue.PendingCount);
        DeferredRowWorkQueue.AssertIdle(prepared);
    }

    /// <summary>
    /// A delayed ticket may help a later active run, but may never duplicate it or revive a completed run.
    /// </summary>
    [Fact]
    public void ShouldClaimCurrentRowsOnceWhenPreviousTicketsArriveDuringAnotherRun()
    {
        // Given: the first run is complete while its three pool tickets remain queued.
        DeferredRowWorkQueue queue = new();
        PreparedRowExecution prepared = new(11, 4, queue.Schedule);
        int[] first = new int[11];
        int[] next = new int[11];
        prepared.Run(row => first[row]++);
        // When: the next caller releases those old tickets while it is processing its own first row.
        prepared.Run(row =>
        {
            next[row]++;
            if (row == 0)
                queue.Drain();
        });
        prepared.Run(row => next[row]++);
        queue.Drain();
        // Then: no old ticket duplicates a row, and a drained partition can be offered again on the third run.
        Assert.All(first, count => Assert.Equal(1, count));
        Assert.All(next, count => Assert.Equal(2, count));
        Assert.Equal(6, queue.AcceptedCount);
        DeferredRowWorkQueue.AssertIdle(prepared);
    }

    /// <summary>A pool callback can consume its ticket before the enqueue call itself returns.</summary>
    [Fact]
    public void ShouldReleaseConsumedTicketWhenQueueExecutesBeforeReturning()
    {
        // Given: an immediate scheduler exercises callback completion inside the enqueue operation.
        int offers = 0;
        bool ExecuteImmediately(IThreadPoolWorkItem work)
        {
            offers++;
            work.Execute();
            return true;
        }
        PreparedRowExecution prepared = new(11, 4, ExecuteImmediately);
        int[] visits = new int[11];
        // When: two runs reuse the partition after its callback already released the pending flag.
        prepared.Run(row => visits[row]++);
        prepared.Run(row => visits[row]++);
        // Then: each run offers all three workers and executes every row once without leaving an active owner.
        Assert.Equal(6, offers);
        Assert.All(visits, count => Assert.Equal(2, count));
        DeferredRowWorkQueue.AssertIdle(prepared);
    }
}
