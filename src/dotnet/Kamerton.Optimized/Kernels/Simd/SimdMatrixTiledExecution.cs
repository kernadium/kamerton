using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Register-tiled row-major matrix and multi-batch dot-product helpers.</summary>
internal static class SimdMatrixTiledExecution
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization | MethodImplOptions.NoInlining)]
    internal static void Dot4<TStorage>(
        ReadOnlySpan<TStorage> left0,
        ReadOnlySpan<TStorage> left1,
        ReadOnlySpan<TStorage> left2,
        ReadOnlySpan<TStorage> left3,
        ReadOnlySpan<TStorage> right,
        out float dot0,
        out float dot1,
        out float dot2,
        out float dot3
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int length = right.Length;
        int laneCount = SimdExecution.LaneCount;
        int vectorEnd = length - (length % laneCount);
        SimdFloatVector sum0 = SimdFloatVector.Zero;
        SimdFloatVector sum1 = SimdFloatVector.Zero;
        SimdFloatVector sum2 = SimdFloatVector.Zero;
        SimdFloatVector sum3 = SimdFloatVector.Zero;
        int index = 0;
        for (; index < vectorEnd; index += laneCount)
        {
            SimdFloatVector rightValues = SimdFloatingStorage<TStorage>.LoadVector(right[index..]);
            sum0 += SimdFloatingStorage<TStorage>.LoadVector(left0[index..]) * rightValues;
            sum1 += SimdFloatingStorage<TStorage>.LoadVector(left1[index..]) * rightValues;
            sum2 += SimdFloatingStorage<TStorage>.LoadVector(left2[index..]) * rightValues;
            sum3 += SimdFloatingStorage<TStorage>.LoadVector(left3[index..]) * rightValues;
        }

        dot0 = sum0.AddLanesInOrder(0.0F);
        dot1 = sum1.AddLanesInOrder(0.0F);
        dot2 = sum2.AddLanesInOrder(0.0F);
        dot3 = sum3.AddLanesInOrder(0.0F);
        for (; index < length; index++)
        {
            float rightScalar = SimdFloatingStorage<TStorage>.Load(right[index]);
            dot0 += SimdFloatingStorage<TStorage>.Load(left0[index]) * rightScalar;
            dot1 += SimdFloatingStorage<TStorage>.Load(left1[index]) * rightScalar;
            dot2 += SimdFloatingStorage<TStorage>.Load(left2[index]) * rightScalar;
            dot3 += SimdFloatingStorage<TStorage>.Load(left3[index]) * rightScalar;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MultiplyColumnSlice<TStorage>(
        ReadOnlySpan<TStorage> left,
        int leftRows,
        int sharedDimension,
        ReadOnlySpan<TStorage> right,
        int rightColumns,
        Span<TStorage> destination,
        int firstColumn,
        int endColumn
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int row = 0;
        int rowTileEnd = leftRows - (leftRows % 4);
        for (; row < rowTileEnd; row += 4)
        {
            MultiplyFourRows(
                left.Slice(checked(row * sharedDimension), sharedDimension),
                left.Slice(checked((row + 1) * sharedDimension), sharedDimension),
                left.Slice(checked((row + 2) * sharedDimension), sharedDimension),
                left.Slice(checked((row + 3) * sharedDimension), sharedDimension),
                sharedDimension,
                right,
                rightColumns,
                destination.Slice(checked(row * rightColumns), rightColumns),
                destination.Slice(checked((row + 1) * rightColumns), rightColumns),
                destination.Slice(checked((row + 2) * rightColumns), rightColumns),
                destination.Slice(checked((row + 3) * rightColumns), rightColumns),
                firstColumn,
                endColumn
            );
        }

        for (; row < leftRows; row++)
        {
            MultiplySingleRow(
                left.Slice(checked(row * sharedDimension), sharedDimension),
                sharedDimension,
                right,
                rightColumns,
                destination.Slice(checked(row * rightColumns), rightColumns),
                firstColumn,
                endColumn
            );
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void MultiplySingleRow<TStorage>(
        ReadOnlySpan<TStorage> leftRow,
        int sharedDimension,
        ReadOnlySpan<TStorage> right,
        int rightColumns,
        Span<TStorage> destinationRow,
        int firstColumn,
        int endColumn
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int laneCount = SimdExecution.LaneCount;
        int quadWidth = laneCount * 4;
        int quadEnd = firstColumn + (((endColumn - firstColumn) / quadWidth) * quadWidth);
        int column = firstColumn;
        for (; column < quadEnd; column += quadWidth)
        {
            MultiplySingleRowQuad(leftRow, sharedDimension, right, rightColumns, destinationRow, column, laneCount);
        }

        int vectorEnd = endColumn - ((endColumn - column) % laneCount);
        for (; column < vectorEnd; column += laneCount)
        {
            SimdFloatVector sum = SimdFloatVector.Zero;
            for (int shared = 0; shared < sharedDimension; shared++)
            {
                SimdFloatVector rightValues = SimdFloatingStorage<TStorage>.LoadVector(
                    right[(checked(shared * rightColumns) + column)..]
                );
                sum += new SimdFloatVector(SimdFloatingStorage<TStorage>.Load(leftRow[shared])) * rightValues;
            }

            SimdFloatingStorage<TStorage>.StoreVector(sum, destinationRow[column..]);
        }

        MultiplySingleRowTail(leftRow, sharedDimension, right, rightColumns, destinationRow, column, endColumn);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MultiplyFourRows<TStorage>(
        ReadOnlySpan<TStorage> left0,
        ReadOnlySpan<TStorage> left1,
        ReadOnlySpan<TStorage> left2,
        ReadOnlySpan<TStorage> left3,
        int sharedDimension,
        ReadOnlySpan<TStorage> right,
        int rightColumns,
        Span<TStorage> destination0,
        Span<TStorage> destination1,
        Span<TStorage> destination2,
        Span<TStorage> destination3,
        int firstColumn,
        int endColumn
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int laneCount = SimdExecution.LaneCount;
        int pairWidth = laneCount * 2;
        int pairEnd = firstColumn + (((endColumn - firstColumn) / pairWidth) * pairWidth);
        int column = firstColumn;
        for (; column < pairEnd; column += pairWidth)
        {
            SimdFloatVector s00 = SimdFloatVector.Zero;
            SimdFloatVector s01 = SimdFloatVector.Zero;
            SimdFloatVector s10 = SimdFloatVector.Zero;
            SimdFloatVector s11 = SimdFloatVector.Zero;
            SimdFloatVector s20 = SimdFloatVector.Zero;
            SimdFloatVector s21 = SimdFloatVector.Zero;
            SimdFloatVector s30 = SimdFloatVector.Zero;
            SimdFloatVector s31 = SimdFloatVector.Zero;
            for (int shared = 0; shared < sharedDimension; shared++)
            {
                int rightOffset = checked(shared * rightColumns) + column;
                SimdFloatVector r0 = SimdFloatingStorage<TStorage>.LoadVector(right[rightOffset..]);
                SimdFloatVector r1 = SimdFloatingStorage<TStorage>.LoadVector(right[(rightOffset + laneCount)..]);
                SimdFloatVector l0 = new(SimdFloatingStorage<TStorage>.Load(left0[shared]));
                SimdFloatVector l1 = new(SimdFloatingStorage<TStorage>.Load(left1[shared]));
                SimdFloatVector l2 = new(SimdFloatingStorage<TStorage>.Load(left2[shared]));
                SimdFloatVector l3 = new(SimdFloatingStorage<TStorage>.Load(left3[shared]));
                s00 += l0 * r0;
                s01 += l0 * r1;
                s10 += l1 * r0;
                s11 += l1 * r1;
                s20 += l2 * r0;
                s21 += l2 * r1;
                s30 += l3 * r0;
                s31 += l3 * r1;
            }

            SimdFloatingStorage<TStorage>.StoreVector(s00, destination0[column..]);
            SimdFloatingStorage<TStorage>.StoreVector(s01, destination0[(column + laneCount)..]);
            SimdFloatingStorage<TStorage>.StoreVector(s10, destination1[column..]);
            SimdFloatingStorage<TStorage>.StoreVector(s11, destination1[(column + laneCount)..]);
            SimdFloatingStorage<TStorage>.StoreVector(s20, destination2[column..]);
            SimdFloatingStorage<TStorage>.StoreVector(s21, destination2[(column + laneCount)..]);
            SimdFloatingStorage<TStorage>.StoreVector(s30, destination3[column..]);
            SimdFloatingStorage<TStorage>.StoreVector(s31, destination3[(column + laneCount)..]);
        }

        if (column < endColumn)
        {
            MultiplySingleRow(left0, sharedDimension, right, rightColumns, destination0, column, endColumn);
            MultiplySingleRow(left1, sharedDimension, right, rightColumns, destination1, column, endColumn);
            MultiplySingleRow(left2, sharedDimension, right, rightColumns, destination2, column, endColumn);
            MultiplySingleRow(left3, sharedDimension, right, rightColumns, destination3, column, endColumn);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MultiplySingleRowQuad<TStorage>(
        ReadOnlySpan<TStorage> leftRow,
        int sharedDimension,
        ReadOnlySpan<TStorage> right,
        int rightColumns,
        Span<TStorage> destinationRow,
        int column,
        int laneCount
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdFloatVector sum0 = SimdFloatVector.Zero;
        SimdFloatVector sum1 = SimdFloatVector.Zero;
        SimdFloatVector sum2 = SimdFloatVector.Zero;
        SimdFloatVector sum3 = SimdFloatVector.Zero;
        int offset1 = laneCount;
        int offset2 = laneCount * 2;
        int offset3 = laneCount * 3;
        for (int shared = 0; shared < sharedDimension; shared++)
        {
            SimdFloatVector leftScalar = new(SimdFloatingStorage<TStorage>.Load(leftRow[shared]));
            int rightOffset = checked(shared * rightColumns) + column;
            sum0 += leftScalar * SimdFloatingStorage<TStorage>.LoadVector(right[rightOffset..]);
            sum1 += leftScalar * SimdFloatingStorage<TStorage>.LoadVector(right[(rightOffset + offset1)..]);
            sum2 += leftScalar * SimdFloatingStorage<TStorage>.LoadVector(right[(rightOffset + offset2)..]);
            sum3 += leftScalar * SimdFloatingStorage<TStorage>.LoadVector(right[(rightOffset + offset3)..]);
        }

        SimdFloatingStorage<TStorage>.StoreVector(sum0, destinationRow[column..]);
        SimdFloatingStorage<TStorage>.StoreVector(sum1, destinationRow[(column + offset1)..]);
        SimdFloatingStorage<TStorage>.StoreVector(sum2, destinationRow[(column + offset2)..]);
        SimdFloatingStorage<TStorage>.StoreVector(sum3, destinationRow[(column + offset3)..]);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MultiplySingleRowTail<TStorage>(
        ReadOnlySpan<TStorage> leftRow,
        int sharedDimension,
        ReadOnlySpan<TStorage> right,
        int rightColumns,
        Span<TStorage> destinationRow,
        int startColumn,
        int endColumn
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        for (int column = startColumn; column < endColumn; column++)
        {
            float sum = 0.0F;
            for (int shared = 0; shared < sharedDimension; shared++)
            {
                sum +=
                    SimdFloatingStorage<TStorage>.Load(leftRow[shared])
                    * SimdFloatingStorage<TStorage>.Load(right[checked((shared * rightColumns) + column)]);
            }

            SimdFloatingStorage<TStorage>.Store(sum, destinationRow, column);
        }
    }
}
