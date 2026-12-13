using System;

namespace Kamerton.Educational.DataType;

/// <summary>A typed read-only row view onto an existing contiguous matrix allocation.</summary>
internal readonly struct ReadOnlyMatrixRow<StorageElement>
    where StorageElement : unmanaged
{
    internal ReadOnlyMatrixRow(TensorView matrix, int row)
    {
        ArgumentNullException.ThrowIfNull(matrix);
        if (matrix.Shape.Rank != 2 || matrix.StridesElements[1] != 1)
        {
            throw new DataTypeException(
                "A contiguous read-only row requires a rank-two matrix with unit column stride."
            );
        }

        ArgumentOutOfRangeException.ThrowIfNegative(row);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((ulong)row, matrix.Shape[0], nameof(row));
        int start = matrix.GetStorageIndex([(ulong)row, 0]);
        Values = new ReadOnlyMemory<StorageElement>(
            matrix.GetStorageArray<StorageElement>(),
            start,
            checked((int)matrix.Shape[1])
        );
    }

    internal ReadOnlyMemory<StorageElement> Values { get; }
}
