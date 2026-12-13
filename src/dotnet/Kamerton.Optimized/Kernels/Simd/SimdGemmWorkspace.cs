using System;
using System.Buffers;
using System.Threading;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Per-worker packed FP32 panel and tile-scratch buffers owned by a workspace or rented per call.</summary>
internal readonly record struct SimdGemmWorkerBuffers(float[] APack, float[] BPack, float[] CScratch);

/// <summary>Reusable per-worker tile storage and owner-keyed schedulers for blocked GEMM calls.</summary>
internal sealed class SimdGemmWorkspace
{
    private SimdGemmWorkerBuffers[] workers = [];
    private PreparedRowExecution?[] schedulersByOwners = [];
    private int active;

    internal static SimdGemmBufferLease Acquire(SimdGemmWorkspace? workspace, int workerCount)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(workerCount, 1);
        if (workspace is not null && Interlocked.CompareExchange(ref workspace.active, 1, 0) == 0)
        {
            try
            {
                PreparedRowExecution? scheduler = workspace.EnsureCapacity(workerCount);
                return new SimdGemmBufferLease(workspace, workspace.workers, scheduler, rented: false);
            }
            catch
            {
                Volatile.Write(ref workspace.active, 0);
                throw;
            }
        }

        return RentTransient(workerCount);
    }

    internal void Release()
    {
        Volatile.Write(ref active, 0);
    }

    internal static ulong KnownRetainedBytes(int workerCount)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(workerCount);
        ulong floatsPerWorker = checked(
            (ulong)SimdGemmTileSizes.APackFloats
            + (ulong)SimdGemmTileSizes.BPackFloats
            + (ulong)SimdGemmTileSizes.CScratchFloats
        );
        return checked((ulong)workerCount * floatsPerWorker * sizeof(float));
    }

    internal static void ReturnWorkerBuffers(SimdGemmWorkerBuffers buffers)
    {
        ArrayPool<float>.Shared.Return(buffers.APack);
        ArrayPool<float>.Shared.Return(buffers.BPack);
        ArrayPool<float>.Shared.Return(buffers.CScratch);
    }

    private PreparedRowExecution? EnsureCapacity(int workerCount)
    {
        if (workers.Length < workerCount)
        {
            SimdGemmWorkerBuffers[] expanded = new SimdGemmWorkerBuffers[workerCount];
            Array.Copy(workers, expanded, workers.Length);
            for (int index = workers.Length; index < workerCount; index++)
            {
                expanded[index] = new SimdGemmWorkerBuffers(
                    new float[SimdGemmTileSizes.APackFloats],
                    new float[SimdGemmTileSizes.BPackFloats],
                    new float[SimdGemmTileSizes.CScratchFloats]
                );
            }

            workers = expanded;
        }

        if (workerCount <= 1)
        {
            return null;
        }

        if (schedulersByOwners.Length <= workerCount)
        {
            Array.Resize(ref schedulersByOwners, workerCount + 1);
        }

        return schedulersByOwners[workerCount] ??= new PreparedRowExecution(workerCount, workerCount);
    }

    private static SimdGemmBufferLease RentTransient(int workerCount)
    {
        SimdGemmWorkerBuffers[] rented = new SimdGemmWorkerBuffers[workerCount];
        int allocated = 0;
        try
        {
            for (; allocated < workerCount; allocated++)
            {
                rented[allocated] = RentSingleWorker();
            }
        }
        catch
        {
            for (int index = 0; index < allocated; index++)
            {
                ReturnWorkerBuffers(rented[index]);
            }

            throw;
        }

        return new SimdGemmBufferLease(null, rented, null, rented: true);
    }

    private static SimdGemmWorkerBuffers RentSingleWorker()
    {
        float[] aPack = ArrayPool<float>.Shared.Rent(SimdGemmTileSizes.APackFloats);
        float[]? bPack = null;
        try
        {
            bPack = ArrayPool<float>.Shared.Rent(SimdGemmTileSizes.BPackFloats);
            float[] cScratch = ArrayPool<float>.Shared.Rent(SimdGemmTileSizes.CScratchFloats);
            return new SimdGemmWorkerBuffers(aPack, bPack, cScratch);
        }
        catch
        {
            if (bPack is not null)
            {
                ArrayPool<float>.Shared.Return(bPack);
            }

            ArrayPool<float>.Shared.Return(aPack);
            throw;
        }
    }
}

/// <summary>Scoped lease over per-worker GEMM packing buffers; returns rented arrays on exit.</summary>
internal readonly ref struct SimdGemmBufferLease
{
    private readonly SimdGemmWorkspace? owner;
    private readonly SimdGemmWorkerBuffers[] buffers;
    private readonly PreparedRowExecution? scheduler;
    private readonly bool rented;

    internal SimdGemmBufferLease(
        SimdGemmWorkspace? owner,
        SimdGemmWorkerBuffers[] buffers,
        PreparedRowExecution? scheduler,
        bool rented
    )
    {
        this.owner = owner;
        this.buffers = buffers;
        this.scheduler = scheduler;
        this.rented = rented;
    }

    internal SimdGemmWorkerBuffers[] Workers => buffers;

    internal void RunOwners(int owners, Action<int> executeOwner)
    {
        if (owners <= 1)
        {
            executeOwner(0);
            return;
        }

        if (scheduler is not null)
        {
            scheduler.Run(executeOwner);
            return;
        }

        ParallelRowExecution.ForEach(owners, owners, executeOwner);
    }

    public void Dispose()
    {
        if (rented)
        {
            for (int index = 0; index < buffers.Length; index++)
            {
                SimdGemmWorkspace.ReturnWorkerBuffers(buffers[index]);
            }

            return;
        }

        owner?.Release();
    }
}
