using Kamerton.Optimized.Kernels;
using Xunit;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Runtime capacity changes keep deferred ticket identities without reviving inactive partitions.</summary>
public sealed class ParallelRowDegreeTests
{
    /// <summary>Changing runtime capacity cannot allocate a new set of queued tickets on every change.</summary>
    [Fact]
    public void ShouldBoundTicketsByPeakDegreeWhenRuntimeCapacityOscillates()
    {
        // Given: the runtime-default degree is queried through the same preparation-time doorway as the real runtime.
        DeferredRowWorkQueue queue = new();
        int processors = 4;
        PreparedRowExecution prepared = new(11, 0, queue.Schedule, () => processors);
        int[] visits = new int[11];
        int[] capacities = [4, 1, 2, 6, 1, 4, 6];
        // Derived: each cycle shrinks, expands, and revisits the peak without draining the pool.
        const int Cycles = 100;
        // When: many degree changes occur while every previously accepted ticket is still queued.
        for (int cycle = 0; cycle < Cycles; cycle++)
        {
            foreach (int capacity in capacities)
            {
                processors = capacity;
                prepared.Run(row => visits[row]++);
                Assert.InRange(queue.PendingCount, 0, 5);
            }
        }
        queue.Drain();
        // Then: only the peak's five pool partitions have tickets, and no old degree repeats any row.
        Assert.Equal(5, queue.AcceptedCount);
        Assert.All(visits, count => Assert.Equal(Cycles * capacities.Length, count));
        DeferredRowWorkQueue.AssertIdle(prepared);
    }

    /// <summary>
    /// Old tickets for inactive partitions cannot join or execute the current smaller partition plan.
    /// </summary>
    [Fact]
    public void ShouldIgnoreInactiveTicketsWhenPoolDrainsAfterDegreeShrinks()
    {
        // Given: a four-owner run completes before any pool ticket starts.
        DeferredRowWorkQueue queue = new();
        int processors = 4;
        PreparedRowExecution prepared = new(11, 0, queue.Schedule, () => processors);
        prepared.Run(_ => { });
        int[] visits = new int[11];
        processors = 2;
        // When: old tickets drain while the new two-owner run is active, then while a serial run is active.
        prepared.Run(row =>
        {
            visits[row]++;
            if (row == 0)
                queue.Drain();
        });
        prepared.Run(_ => { });
        processors = 1;
        prepared.Run(row =>
        {
            visits[row]++;
            if (row == 0)
                queue.Drain();
        });
        // Then: inactive tickets neither use their old bounds nor decrement the active call's completion count.
        Assert.All(visits, count => Assert.Equal(2, count));
        DeferredRowWorkQueue.AssertIdle(prepared);
    }
}
