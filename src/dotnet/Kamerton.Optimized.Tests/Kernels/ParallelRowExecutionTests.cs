using System;
using System.Reflection;
using System.Threading;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Xunit;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Checks fixed logical ownership and joined, deterministic failure publication.</summary>
public sealed class ParallelRowExecutionTests
{
    /// <summary>Reused setup cannot retain an exception or an input callback after its joined call.</summary>
    [Theory]
    [InlineData(1, Label = "serial-original-error")]
    [InlineData(4, Label = "parallel-lowest-row")]
    public void ShouldClearJoinedStateWhenPreparedRowsFailThenSucceed(int degree)
    {
        // Given: the same actual scheduler owner, and recognizable failures at two logical rows.
        PreparedRowExecution prepared = new(11, degree);
        KernelException first = new(KernelException.NonFinite, "row-one");
        KernelException later = new(KernelException.ExtentOverflow, "row-nine");
        // When: one call fails and a later valid call reuses the same setup.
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
        FieldInfo failures = typeof(PreparedRowExecution).GetField(
            "failures",
            BindingFlags.Instance | BindingFlags.NonPublic
        )!;
        object slots = failures.GetValue(prepared)!;
        int[] visits = new int[11];
        prepared.Run(row => Interlocked.Increment(ref visits[row]));
        // Then: every row completed once, storage was reused and no active callback/failure escaped.
        Assert.All(visits, count => Assert.Equal(1, count));
        Assert.Same(slots, failures.GetValue(prepared));
        Assert.All((Exception?[])slots, Assert.Null);
        Assert.Null(
            typeof(PreparedRowExecution)
                .GetField("active", BindingFlags.Instance | BindingFlags.NonPublic)!
                .GetValue(prepared)
        );
    }

    /// <summary>Reentrant use refuses rather than replacing callbacks underneath active workers.</summary>
    [Fact]
    public void ShouldRefuseReentrancyWhenPreparedRowOwnerIsActive()
    {
        // Given: a serial callback attempting to reenter its own active owner.
        PreparedRowExecution prepared = new(1, 1);
        int visits = 0;

        // When: the active guard refuses the reentry, and a later call then uses the owner.
        Assert.Throws<InvalidOperationException>(() => prepared.Run(_ => prepared.Run(_ => { })));
        prepared.Run(_ => visits++);

        // Then: the refusal released the owner, so the later call visited its row.
        Assert.Equal(1, visits);
    }

    /// <summary>Verifies no worker duplicates or omits a logical row.</summary>
    [Theory]
    [InlineData(1, Label = "serial")]
    [InlineData(2, Label = "two_workers")]
    [InlineData(4, Label = "four_workers")]
    public void ShouldVisitEveryRowOnceWhenFixedPartitionsAreJoined(int degree)
    {
        // Given: An uneven extent needs both full and short logical partitions.
        int[] visits = new int[11];

        // When: The row scheduler completes before returning to its caller.
        ParallelRowExecution.ForEach(visits.Length, degree, row => Interlocked.Increment(ref visits[row]));

        // Then: All logical rows have exactly one completed visit.
        Assert.All(visits, count => Assert.Equal(1, count));
    }

    /// <summary>Verifies scheduling cannot replace the lowest-row typed failure.</summary>
    [Theory]
    [InlineData(1, Label = "serial")]
    [InlineData(2, Label = "two_workers")]
    [InlineData(4, Label = "four_workers")]
    public void ShouldPublishLowestLogicalFailureWhenSeveralPartitionsFail(int degree)
    {
        // Given: Two logical rows fail with independently recognizable typed errors.
        KernelException first = new(KernelException.NonFinite, "row one");
        KernelException later = new(KernelException.ExtentOverflow, "row nine");
        int active = 0;

        // When: Workers fail in their owned ranges and the scheduler joins them.
        KernelException actual = Assert.Throws<KernelException>(() => ParallelRowExecution.ForEach(11, degree, row =>
            {
                Interlocked.Increment(ref active);
                try
                {
                    if (row == 1)
                    {
                        throw first;
                    }

                    if (row == 9)
                    {
                        throw later;
                    }
                }
                finally
                {
                    Interlocked.Decrement(ref active);
                }
            }));

        // Then: The original lowest-row exception survives, without an active worker.
        Assert.Same(first, actual);
        Assert.Equal(0, active);
    }

    /// <summary>Verifies a single row remains on its caller despite larger requested capacity.</summary>
    [Fact]
    public void ShouldKeepSingleRowOnCallerWhenRequestedCapacityIsLarger()
    {
        // Given: One row cannot use four workers.
        int caller = Environment.CurrentManagedThreadId;
        int executed = 0;

        // When: Effective capacity is clamped to the one nonempty row owner.
        ParallelRowExecution.ForEach(1, 4, _ => executed = Environment.CurrentManagedThreadId);

        // Then: The work completed on the caller rather than scheduling an empty partition set.
        Assert.Equal(caller, executed);
    }

    /// <summary>Verifies a small multirow batch uses its nonempty owners instead of a serial cliff.</summary>
    [Fact]
    public void ShouldUseTwoOwnersWhenRequestedDegreeExceedsTwoRows()
    {
        // Given: Two rows and excess requested capacity must rendezvous on distinct owners.
        using Barrier owners = new(2);
        int[] threads = new int[2];
        bool[] joined = new bool[2];

        // When: Existing explicit per-call degree is clamped to the two useful partitions.
        ParallelRowExecution.ForEach(2, 32, row =>
        {
            threads[row] = Environment.CurrentManagedThreadId;
            joined[row] = owners.SignalAndWait(TimeSpan.FromSeconds(5));
        });

        // Then: Both owners were live together, and no requested-capacity serial fallback ran.
        Assert.All(joined, Assert.True);
        Assert.NotEqual(threads[0], threads[1]);
    }

    /// <summary>Verifies no row creates an empty owner or invokes a callback.</summary>
    [Fact]
    public void ShouldSkipCallbackWhenRowExtentIsEmpty()
    {
        // Given: A valid empty row extent and positive requested capacity.
        int calls = 0;

        // When: Effective owner count is zero.
        ParallelRowExecution.ForEach(0, 4, _ => calls++);

        // Then: No callback or empty partition was published.
        Assert.Equal(0, calls);
    }
}
