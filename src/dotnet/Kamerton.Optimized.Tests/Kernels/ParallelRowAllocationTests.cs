using System;
using System.Threading;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Simd;
using Xunit;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Checks that a prepared row owner schedules its partitions without allocating per call.</summary>
[Collection(nameof(SerialAllocationMeasurements))]
[Trait("Category", "Allocation")]
public sealed class ParallelRowAllocationTests
{
    private const int Calls = SerialAllocationMeasurements.MeasuredIterations;

    /// <summary>
    /// A reused owner must not allocate per call: every forward schedules its projections through one.
    /// </summary>
    [Theory]
    [InlineData(2, Label = "two_partitions")]
    [InlineData(4, Label = "four_partitions")]
    public void ShouldNotAllocateWhenPreparedRowsRunAgain(int degree)
    {
        // Given: a prepared owner and a callback created once.
        PreparedRowExecution prepared = new(8, degree);
        int[] visits = new int[8];
        void Visit(int row)
        {
            Interlocked.Increment(ref visits[row]);
        }
        Action<int> visit = Visit;

        // When: the same owner runs the same callback repeatedly after warming up.
        long allocated = MeasureRuns(prepared, visit);

        // Then: the caller allocates nothing beyond bounded pool growth, and every row runs once per call.
        Assert.InRange(allocated, 0, SerialAllocationMeasurements.ThreadPoolGrowthAllowanceBytes);
        Assert.All(visits, count => Assert.Equal(2 * Calls, count));
    }

    /// <summary>
    /// With an injected immediate scheduler, a reused prepared row execution allocates literally zero managed bytes.
    /// </summary>
    [Theory]
    [InlineData(2, Label = "two_partitions_injected")]
    [InlineData(4, Label = "four_partitions_injected")]
    public void ShouldAllocateZeroBytesWhenPreparedRowsUseInjectedScheduler(int degree)
    {
        // Given: an immediate queueWork delegate isolates PreparedRowExecution from ThreadPool queue growth.
        int offers = 0;
        bool ExecuteImmediately(IThreadPoolWorkItem work)
        {
            offers++;
            work.Execute();
            return true;
        }
        PreparedRowExecution prepared = new(8, degree, ExecuteImmediately);
        int[] visits = new int[8];
        void Visit(int row)
        {
            visits[row]++;
        }
        Action<int> visit = Visit;

        // When: the prepared execution repeats partitioned dispatch through the injected scheduler after warm-up.
        long allocated = MeasureRuns(prepared, visit);

        // Then: caller-thread allocation is exact zero, every worker partition is offered, and every row runs.
        Assert.Equal(0, allocated);
        Assert.Equal(2 * Calls * (degree - 1), offers);
        Assert.All(visits, count => Assert.Equal(2 * Calls, count));
    }

    /// <summary>
    /// Feature-partitioned prepared projections must scale small batches across workers without per-call allocation.
    /// </summary>
    [Theory]
    [InlineData(1, 4, Label = "b1-four-feature-owners")]
    [InlineData(2, 4, Label = "b2-four-feature-owners")]
    [InlineData(3, 4, Label = "b3-four-feature-owners")]
    [InlineData(4, 4, Label = "b4-four-feature-owners")]
    public void ShouldNotAllocateWhenPreparedSmallBatchProjectionUsesFeaturePartitions(int batchSize, int degree)
    {
        // Given: a prepared projection sized for a small batch and width wider than worker degree.
        int inputWidth = SimdExecution.LaneCount;
        int outputWidth = 4 * SimdExecution.LaneCount;
        Assert.True(SimdProjectionExecution.ShouldPartitionByFeatures(batchSize, outputWidth, degree, out int owners));
        Assert.Equal(degree, owners);
        float[] input = new float[batchSize * inputWidth];
        float[] weight = new float[outputWidth * inputWidth];
        float[] destination = new float[batchSize * outputWidth];
        PreparedProjectionRows<float> prepared = new(batchSize, degree, outputWidth);
        for (int call = 0; call < Calls; call++)
        {
            SimdProjectionExecution.ProjectRows<float>(
                input,
                batchSize,
                inputWidth,
                weight,
                outputWidth,
                destination,
                degree,
                prepared
            );
        }

        // When: the prepared small-batch projection runs repeatedly through its feature workers.
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int call = 0; call < Calls; call++)
        {
            SimdProjectionExecution.ProjectRows<float>(
                input,
                batchSize,
                inputWidth,
                weight,
                outputWidth,
                destination,
                degree,
                prepared
            );
        }

        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        // Then: caller-thread allocation remains bounded to potential pool growth.
        Assert.InRange(allocated, 0, SerialAllocationMeasurements.ThreadPoolGrowthAllowanceBytes);
    }

    private static long MeasureRuns(PreparedRowExecution prepared, Action<int> visit)
    {
        for (int call = 0; call < Calls; call++)
        {
            prepared.Run(visit);
        }

        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int call = 0; call < Calls; call++)
        {
            prepared.Run(visit);
        }

        return GC.GetAllocatedBytesForCurrentThread() - before;
    }
}
