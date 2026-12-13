using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Portable-SIMD row-major matrix and affine-projection primitives.</summary>
internal static class SimdMatrixExecution
{
    internal static void MultiplyRows<TStorage>(
        ReadOnlyMemory<TStorage> left,
        int leftRows,
        int sharedDimension,
        ReadOnlyMemory<TStorage> right,
        int rightColumns,
        Memory<TStorage> destination,
        int maximumDegree = 0,
        SimdGemmWorkspace? workspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdExecution.RequireAvailable();
        RequireMatrixExtents(left.Span, leftRows, sharedDimension, right.Span, rightColumns, destination.Span);
        if (SimdGemmRowBlockedExecution.ShouldUseBlockedMatrixMultiply(leftRows, sharedDimension, rightColumns))
        {
            SimdGemmRowBlockedExecution.ExecuteMatrixMultiply(
                left,
                leftRows,
                sharedDimension,
                right,
                rightColumns,
                destination,
                maximumDegree,
                workspace
            );
            return;
        }

        MultiplyDirectRows(left, leftRows, sharedDimension, right, rightColumns, destination, maximumDegree);
    }

    private static void MultiplyDirectRows<TStorage>(
        ReadOnlyMemory<TStorage> left,
        int leftRows,
        int sharedDimension,
        ReadOnlyMemory<TStorage> right,
        int rightColumns,
        Memory<TStorage> destination,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int requestedWorkers = ParallelRowExecution.EffectiveDegree(int.MaxValue, maximumDegree);
        if (requestedWorkers <= 1)
        {
            SimdMatrixTiledExecution.MultiplyColumnSlice(
                left.Span,
                leftRows,
                sharedDimension,
                right.Span,
                rightColumns,
                destination.Span,
                0,
                rightColumns
            );
            return;
        }

        if (
            leftRows < 4
            && SimdMatrixPartitioning.TryMultiplySmallRows(
                left,
                leftRows,
                sharedDimension,
                right,
                rightColumns,
                destination,
                requestedWorkers
            )
        )
        {
            return;
        }

        if (
            leftRows >= 4
            && SimdMatrixPartitioning.TryMultiplyFourRowPartitioned(
                left,
                leftRows,
                sharedDimension,
                right,
                rightColumns,
                destination,
                requestedWorkers
            )
        )
        {
            return;
        }

        ParallelRowExecution.ForEach(leftRows, maximumDegree, row =>
            SimdMatrixTiledExecution.MultiplySingleRow(
                left.Span.Slice(checked(row * sharedDimension), sharedDimension),
                sharedDimension,
                right.Span,
                rightColumns,
                destination.Span.Slice(checked(row * rightColumns), rightColumns),
                0,
                rightColumns
            )
        );
    }

    internal static void Multiply<TStorage>(
        ReadOnlySpan<TStorage> left,
        int leftRows,
        int sharedDimension,
        ReadOnlySpan<TStorage> right,
        int rightColumns,
        Span<TStorage> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdExecution.RequireAvailable();
        RequireMatrixExtents(left, leftRows, sharedDimension, right, rightColumns, destination);
        if (SimdGemmRowBlockedExecution.ShouldUseBlockedMatrixMultiply(leftRows, sharedDimension, rightColumns))
        {
            SimdGemmRowBlockedExecution.ExecuteSpanMatrixMultiply(
                left,
                leftRows,
                sharedDimension,
                right,
                rightColumns,
                destination
            );
            return;
        }

        SimdMatrixTiledExecution.MultiplyColumnSlice(
            left,
            leftRows,
            sharedDimension,
            right,
            rightColumns,
            destination,
            0,
            rightColumns
        );
    }

    // Optimized at its first call and kept out of line: compiled on its own, its loop and lane sum stay in
    // registers; inlined into the row kernel, the JIT kept the loaded vectors on the stack in every iteration.
    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    internal static float Dot<TStorage>(ReadOnlySpan<TStorage> left, ReadOnlySpan<TStorage> right)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        if (left.Length != right.Length)
        {
            throw new ArgumentException("Dot-product operands must have equal lengths.");
        }

        SimdExecution.RequireAvailable();
        // Each lane sums products at indices lane + chunk*runtime_width, in chunk order.
        // Then sum lanes ascending and append the scalar tail: changing width changes grouping,
        // so fixed-width self-repeatability does not imply old narrower-bit equivalence.
        SimdFloatVector vectorSum = SimdFloatVector.Zero;
        int vectorEnd = left.Length - (left.Length % SimdExecution.LaneCount);
        int index = 0;
        for (; index < vectorEnd; index += SimdExecution.LaneCount)
        {
            vectorSum +=
                SimdFloatingStorage<TStorage>.LoadVector(left[index..])
                * SimdFloatingStorage<TStorage>.LoadVector(right[index..]);
        }

        float sum = vectorSum.AddLanesInOrder(0.0F);

        for (; index < left.Length; index++)
        {
            sum += SimdFloatingStorage<TStorage>.Load(left[index]) * SimdFloatingStorage<TStorage>.Load(right[index]);
        }

        return sum;
    }

    private static void RequireMatrixExtents<TStorage>(
        ReadOnlySpan<TStorage> left,
        int leftRows,
        int sharedDimension,
        ReadOnlySpan<TStorage> right,
        int rightColumns,
        ReadOnlySpan<TStorage> destination
    )
    {
        if (
            left.Length != checked(leftRows * sharedDimension)
            || right.Length != checked(sharedDimension * rightColumns)
            || destination.Length != checked(leftRows * rightColumns)
        )
        {
            throw new ArgumentException("Matrix storage does not match its declared dimensions.");
        }
    }
}

/// <summary>1D and 2D parallel tile schedulers over exact SIMD column-slice matrix kernels.</summary>
internal static class SimdMatrixPartitioning
{
    internal static (int ColumnVectors, int ColumnSlices, int TileCount, int Owners) PlanSingleRowTiles(
        int leftRows,
        int rightColumns,
        int requestedWorkers
    )
    {
        int columnVectors = rightColumns / SimdExecution.LaneCount;
        int columnSlices = Math.Min(columnVectors, (requestedWorkers + leftRows - 1) / leftRows);
        int tileCount = checked(leftRows * columnSlices);
        int owners = Math.Min(tileCount, requestedWorkers);
        return (columnVectors, columnSlices, tileCount, owners);
    }

    internal static bool TryMultiplySmallRows<TStorage>(
        ReadOnlyMemory<TStorage> left,
        int leftRows,
        int sharedDimension,
        ReadOnlyMemory<TStorage> right,
        int rightColumns,
        Memory<TStorage> destination,
        int requestedWorkers
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        if (sharedDimension < SimdExecution.LaneCount || rightColumns < SimdExecution.LaneCount)
        {
            return false;
        }

        (int columnVectors, int columnSlices, _, _) = PlanSingleRowTiles(leftRows, rightColumns, requestedWorkers);
        if (columnSlices <= 1)
        {
            return false;
        }

        MultiplySingleRowTiles(
            left,
            leftRows,
            sharedDimension,
            right,
            rightColumns,
            destination,
            columnVectors,
            columnSlices,
            requestedWorkers
        );
        return true;
    }

    internal static bool TryMultiplyFourRowPartitioned<TStorage>(
        ReadOnlyMemory<TStorage> left,
        int leftRows,
        int sharedDimension,
        ReadOnlyMemory<TStorage> right,
        int rightColumns,
        Memory<TStorage> destination,
        int requestedWorkers
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int pairWidth = SimdExecution.LaneCount * 2;
        if (rightColumns < pairWidth)
        {
            return false;
        }

        int columnPairs = rightColumns / pairWidth;
        if (columnPairs >= requestedWorkers)
        {
            MultiplyByColumnVectors(
                left,
                leftRows,
                sharedDimension,
                right,
                rightColumns,
                destination,
                2,
                requestedWorkers
            );
            return true;
        }

        // Narrow right widths (e.g. 64..170 columns on AVX-512) expose fewer column pairs than physical cores.
        // Partition across 2D (rowTile, columnPair) tiles to preserve 4-row register reuse while spreading work
        // across up to min(tiles, requestedWorkers) workers.
        int rowBlockCount = (leftRows + 3) / 4;
        if (rowBlockCount > 1)
        {
            int rowSlices = Math.Min(rowBlockCount, (requestedWorkers + columnPairs - 1) / columnPairs);
            MultiplyFourRowTiles(
                left,
                leftRows,
                sharedDimension,
                right,
                rightColumns,
                destination,
                rowBlockCount,
                rowSlices,
                columnPairs,
                requestedWorkers
            );
            return true;
        }

        // Here leftRows == 4 and rightColumns >= 2 * LaneCount, so tileCount = leftRows * columnSlices >= 4.
        (int columnVectors, int columnSlices, _, _) = PlanSingleRowTiles(leftRows, rightColumns, requestedWorkers);
        MultiplySingleRowTiles(
            left,
            leftRows,
            sharedDimension,
            right,
            rightColumns,
            destination,
            columnVectors,
            columnSlices,
            requestedWorkers
        );
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MultiplySingleRowTiles<TStorage>(
        ReadOnlyMemory<TStorage> left,
        int leftRows,
        int sharedDimension,
        ReadOnlyMemory<TStorage> right,
        int rightColumns,
        Memory<TStorage> destination,
        int columnVectors,
        int columnSlices,
        int requestedWorkers
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int tileCount = checked(leftRows * columnSlices);
        int owners = Math.Min(tileCount, requestedWorkers);
        int laneCount = SimdExecution.LaneCount;
        ParallelRowExecution.ForEach(tileCount, owners, tileIndex =>
        {
            int row = tileIndex / columnSlices;
            int slice = tileIndex % columnSlices;
            int firstColumn = checked((int)((long)columnVectors * slice / columnSlices) * laneCount);
            int endColumn =
                slice + 1 == columnSlices
                    ? rightColumns
                    : checked((int)((long)columnVectors * (slice + 1) / columnSlices) * laneCount);
            SimdMatrixTiledExecution.MultiplySingleRow(
                left.Span.Slice(checked(row * sharedDimension), sharedDimension),
                sharedDimension,
                right.Span,
                rightColumns,
                destination.Span.Slice(checked(row * rightColumns), rightColumns),
                firstColumn,
                endColumn
            );
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MultiplyFourRowTiles<TStorage>(
        ReadOnlyMemory<TStorage> left,
        int leftRows,
        int sharedDimension,
        ReadOnlyMemory<TStorage> right,
        int rightColumns,
        Memory<TStorage> destination,
        int rowBlockCount,
        int rowSlices,
        int columnPairs,
        int requestedWorkers
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int tileCount = checked(rowSlices * columnPairs);
        int owners = Math.Min(tileCount, requestedWorkers);
        int pairWidth = SimdExecution.LaneCount * 2;
        ParallelRowExecution.ForEach(tileCount, owners, tileIndex =>
        {
            int rowSlice = tileIndex / columnPairs;
            int colSlice = tileIndex % columnPairs;
            int firstRow = checked((int)((long)rowBlockCount * rowSlice / rowSlices) * 4);
            int endRow =
                rowSlice + 1 == rowSlices
                    ? leftRows
                    : checked((int)((long)rowBlockCount * (rowSlice + 1) / rowSlices) * 4);
            int tileRows = endRow - firstRow;
            int firstColumn = checked(colSlice * pairWidth);
            int endColumn = colSlice + 1 == columnPairs ? rightColumns : checked((colSlice + 1) * pairWidth);
            SimdMatrixTiledExecution.MultiplyColumnSlice(
                left.Span.Slice(checked(firstRow * sharedDimension), checked(tileRows * sharedDimension)),
                tileRows,
                sharedDimension,
                right.Span,
                rightColumns,
                destination.Span.Slice(checked(firstRow * rightColumns), checked(tileRows * rightColumns)),
                firstColumn,
                endColumn
            );
        });
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MultiplyByColumnVectors<TStorage>(
        ReadOnlyMemory<TStorage> left,
        int leftRows,
        int sharedDimension,
        ReadOnlyMemory<TStorage> right,
        int rightColumns,
        Memory<TStorage> destination,
        int vectorsPerGroup,
        int owners
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int groupWidth = SimdExecution.LaneCount * vectorsPerGroup;
        int groupCount = rightColumns / groupWidth;
        // Split only between aligned vector groups. The last owner also stores any remaining columns and scalar tail.
        ParallelRowExecution.ForEach(owners, owners, owner =>
        {
            int firstGroup = (int)((long)groupCount * owner / owners);
            int endColumn =
                owner + 1 == owners ? rightColumns : (int)((long)groupCount * (owner + 1) / owners) * groupWidth;
            SimdMatrixTiledExecution.MultiplyColumnSlice(
                left.Span,
                leftRows,
                sharedDimension,
                right.Span,
                rightColumns,
                destination.Span,
                firstGroup * groupWidth,
                endColumn
            );
        });
    }
}
