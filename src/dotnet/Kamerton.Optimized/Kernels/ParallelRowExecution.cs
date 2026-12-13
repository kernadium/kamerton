using System;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Threading;
using Kamerton.Optimized.Configuration;

namespace Kamerton.Optimized.Kernels;

/// <summary>Joined workers over fixed, independent logical output rows.</summary>
internal static class ParallelRowExecution
{
    // Derived: 2,048 elements (~8 KiB fp32 / 4 KiB bf16) keeps per-core row strips above thread-pool
    // dispatch overhead while scaling multi-row non-projection layers across all physical cores.
    // Single-row (batch-1) inputs always resolve to degree 1 with zero pool dispatch.
    internal const int MinimumElementwiseWorkPerWorker = 2048;

    internal static void ForEach(int rowCount, int maximumDegree, Action<int> executeRow)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(rowCount);
        ArgumentOutOfRangeException.ThrowIfNegative(maximumDegree);
        ArgumentNullException.ThrowIfNull(executeRow);
        if (EffectiveDegree(rowCount, maximumDegree) <= 1)
        {
            for (int row = 0; row < rowCount; row++)
                executeRow(row);
            return;
        }
        PreparedRowExecution execution = new(rowCount, maximumDegree);
        execution.Run(executeRow);
    }

    internal static void ForEachElementwise(int rowCount, int rowWidth, Action<int> executeRow, int maximumDegree = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(rowCount);
        ArgumentOutOfRangeException.ThrowIfNegative(maximumDegree);
        ArgumentNullException.ThrowIfNull(executeRow);
        int degree = EffectiveElementwiseDegree(rowCount, rowWidth, maximumDegree);
        if (degree <= 1)
        {
            for (int row = 0; row < rowCount; row++)
                executeRow(row);
            return;
        }
        PreparedRowExecution execution = new(rowCount, degree);
        execution.Run(executeRow);
    }

    internal static int EffectiveElementwiseDegree(int rowCount, int rowWidth, int maximumDegree = 0)
    {
        if (rowCount <= 1 || rowWidth <= 0)
        {
            return 1;
        }
        long totalWork = (long)rowCount * rowWidth;
        int workLimited = (int)Math.Min(int.MaxValue, totalWork / MinimumElementwiseWorkPerWorker);
        if (workLimited <= 1)
        {
            return 1;
        }
        int requestedDegree = maximumDegree == 0 ? ProcessorTopology.DefaultWorkerCount : maximumDegree;
        return Math.Min(Math.Min(requestedDegree, rowCount), workLimited);
    }

    internal static int EffectiveDegree(int rowCount, int maximumDegree)
    {
        int requestedDegree = maximumDegree == 0 ? ProcessorTopology.DefaultWorkerCount : maximumDegree;
        return Math.Min(requestedDegree, rowCount);
    }
}

/// <summary>Exclusive reusable setup for the same joined row-partition algorithm.</summary>
/// <remarks>
/// <para>
/// <see cref="Run"/> and the partition loops schedule every batch row of every projection, so they are compiled
/// optimized at their first call: with tiered compilation they stayed unoptimized for seconds in a fresh process.
/// </para>
/// <para>
/// The partitions are reusable thread-pool work items, and the caller runs every partition that no pool thread has
/// started. Each partition retains at most one queued ticket, even when the caller steals many consecutive calls.
/// Once capacity is prepared, scheduling is designed to reuse those work items rather than allocate per call.
/// Allocation tests measure the caller thread only; they do not rule out worker-thread or runtime queue allocation.
/// Parallel.For allocated its tasks and loop state on every call, about 22.7 KB per forward, and garbage collection
/// paused forwards.
/// </para>
/// </remarks>
internal sealed class PreparedRowExecution
{
    private readonly object completionGate = new();
    private readonly int rowCount;
    private readonly int maximumDegree;
    private readonly Func<IThreadPoolWorkItem, bool> queueWork;
    private readonly Func<int> defaultDegree;
    private Action<int>? active;
    private Exception?[] failures = [];
    private PartitionWork[] partitions = [];
    private int degree;
    private int unfinishedPartitions;
    private int callerWaiting;

    internal PreparedRowExecution(
        int rowCount,
        int maximumDegree,
        Func<IThreadPoolWorkItem, bool>? queueWork = null,
        Func<int>? defaultDegree = null
    )
    {
        ArgumentOutOfRangeException.ThrowIfNegative(rowCount);
        ArgumentOutOfRangeException.ThrowIfNegative(maximumDegree);
        this.rowCount = rowCount;
        this.maximumDegree = maximumDegree;
        this.queueWork = queueWork ?? QueueThreadPoolWork;
        this.defaultDegree = defaultDegree ?? QueryDefaultDegree;
        ConfigureDegree();
    }

    private static bool QueueThreadPoolWork(IThreadPoolWorkItem work) =>
        ThreadPool.UnsafeQueueUserWorkItem(work, preferLocal: false);

    private static int QueryDefaultDegree() => ProcessorTopology.DefaultWorkerCount;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal void Run(Action<int> executeRow)
    {
        ArgumentNullException.ThrowIfNull(executeRow);
        if (Interlocked.CompareExchange(ref active, executeRow, null) is not null)
        {
            throw new InvalidOperationException("Prepared row execution is already active.");
        }
        try
        {
            ConfigureDegree();
            if (degree <= 1)
            {
                for (int row = 0; row < rowCount; row++)
                {
                    executeRow(row);
                }
                return;
            }

            RunPartitions();
            foreach (Exception? failure in failures)
            {
                if (failure is not null)
                {
                    ExceptionDispatchInfo.Capture(failure).Throw();
                }
            }
        }
        finally
        {
            Array.Clear(failures);
            Volatile.Write(ref active, null);
        }
    }

    private void ConfigureDegree()
    {
        // Zero requests the default degree, one worker per physical core; an explicit positive value caps this call.
        // Only nonempty row owners are useful: clamp capacity instead of serializing small batches.
        int nextDegree = Math.Min(rowCount, maximumDegree == 0 ? defaultDegree() : maximumDegree);
        if (nextDegree > partitions.Length)
        {
            // Keep identities across degree changes: a busy pool may still hold tickets for inactive partitions.
            PartitionWork[] expanded = new PartitionWork[nextDegree];
            Array.Copy(partitions, expanded, partitions.Length);
            for (int partition = partitions.Length; partition < nextDegree; partition++)
            {
                expanded[partition] = new PartitionWork(this, partition);
            }
            failures = new Exception?[nextDegree];
            partitions = expanded;
        }
        degree = nextDegree;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunPartitions()
    {
        Volatile.Write(ref unfinishedPartitions, degree);
        for (int partition = 0; partition < degree; partition++)
        {
            partitions[partition].Arm();
        }

        // Partition 0 is the caller's; the others are offered to the pool, and the caller takes any not yet started.
        Exception? schedulingFailure = null;
        for (int partition = 1; partition < degree; partition++)
        {
            try
            {
                partitions[partition].OfferToPool(queueWork);
            }
            catch (Exception error)
            {
                schedulingFailure = error;
                break;
            }
        }

        for (int partition = 0; partition < degree; partition++)
        {
            partitions[partition].TryExecute();
        }

        // Spin briefly for microsecond partitions, then park on a monitor if a worker is preempted.
        WaitForPartitions();
        // A rejected ticket stays on the caller; a thrown enqueue error is propagated only after every owner joins.
        if (schedulingFailure is not null)
        {
            ExceptionDispatchInfo.Capture(schedulingFailure).Throw();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void WaitForPartitions()
    {
        SpinWait waiting = default;
        for (int spin = 0; spin < 64 && Volatile.Read(ref unfinishedPartitions) != 0; spin++)
        {
            waiting.SpinOnce(sleep1Threshold: -1);
        }

        if (Volatile.Read(ref unfinishedPartitions) == 0)
        {
            return;
        }

        lock (completionGate)
        {
            Volatile.Write(ref callerWaiting, 1);
            try
            {
                // Full barrier pairs with Interlocked.Decrement in workers so neither side can miss the handoff.
                Interlocked.MemoryBarrier();
                while (Volatile.Read(ref unfinishedPartitions) != 0)
                {
                    Monitor.Wait(completionGate);
                }
            }
            finally
            {
                Volatile.Write(ref callerWaiting, 0);
            }
        }
    }

    private void SignalCompletion()
    {
        lock (completionGate)
        {
            Monitor.Pulse(completionGate);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ExecutePartition(int partition)
    {
        // Partition owns [floor(partition*rows/degree), floor((partition+1)*rows/degree)).
        int firstRow = checked((int)((long)rowCount * partition / degree));
        int lastRow = checked((int)((long)rowCount * (partition + 1) / degree));
        for (int row = firstRow; row < lastRow; row++)
        {
            try
            {
                active!(row);
            }
            catch (Exception error)
            {
                failures[partition] = error;
                break;
            }
        }
    }

    /// <summary>One partition as a reusable work item; exactly one thread claims it on each call.</summary>
    /// <remarks>
    /// A late ticket may claim a later call's armed partition, but never an inactive partition. Caller stealing clears
    /// only the claim, not the pending-ticket flag, so a starved pool cannot accumulate another ticket on each call.
    /// </remarks>
    private sealed class PartitionWork(PreparedRowExecution owner, int partition) : IThreadPoolWorkItem
    {
        private int claimable;
        private int ticketPending;

        public void Execute()
        {
            bool claimed = TryClaim();
            // Inspect the claim before releasing the ticket. If a later call arms between these two operations,
            // it may stay on the caller, but cannot be executed twice or lose a newer ticket's pending flag.
            Volatile.Write(ref ticketPending, 0);
            if (claimed)
                ExecuteClaimedPartition();
        }

        internal void OfferToPool(Func<IThreadPoolWorkItem, bool> queueWork)
        {
            if (Interlocked.CompareExchange(ref ticketPending, 1, 0) != 0)
                return;
            try
            {
                // False or an exception means no ticket was accepted; leave the partition available to the caller.
                if (!queueWork(this))
                    Volatile.Write(ref ticketPending, 0);
            }
            catch
            {
                Volatile.Write(ref ticketPending, 0);
                throw;
            }
        }

        internal void Arm()
        {
            Volatile.Write(ref claimable, 1);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        internal void TryExecute()
        {
            if (TryClaim())
                ExecuteClaimedPartition();
        }

        private bool TryClaim() => Interlocked.Exchange(ref claimable, 0) == 1;

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void ExecuteClaimedPartition()
        {
            try
            {
                owner.ExecutePartition(partition);
            }
            finally
            {
                if (
                    Interlocked.Decrement(ref owner.unfinishedPartitions) == 0
                    && Volatile.Read(ref owner.callerWaiting) != 0
                )
                {
                    owner.SignalCompletion();
                }
            }
        }
    }
}
