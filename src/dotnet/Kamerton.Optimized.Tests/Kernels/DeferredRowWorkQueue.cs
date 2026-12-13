using System.Collections.Generic;
using System.Reflection;
using System.Threading;
using Kamerton.Optimized.Kernels;
using Xunit;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>A saturated pool whose accepted tickets run only when the test explicitly releases them.</summary>
internal sealed class DeferredRowWorkQueue
{
    private readonly Queue<IThreadPoolWorkItem> pending = new();

    internal int PendingCount => pending.Count;
    internal int AcceptedCount { get; private set; }

    internal bool Schedule(IThreadPoolWorkItem work)
    {
        pending.Enqueue(work);
        AcceptedCount++;
        return true;
    }

    internal void Drain()
    {
        while (pending.TryDequeue(out IThreadPoolWorkItem? work))
            work.Execute();
    }

    internal static void AssertIdle(PreparedRowExecution prepared)
    {
        const BindingFlags Fields = BindingFlags.Instance | BindingFlags.NonPublic;
        Assert.Equal(0, typeof(PreparedRowExecution).GetField("unfinishedPartitions", Fields)!.GetValue(prepared));
        Assert.Null(typeof(PreparedRowExecution).GetField("active", Fields)!.GetValue(prepared));
    }
}
