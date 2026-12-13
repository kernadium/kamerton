using System;

namespace Kamerton.Educational.DataType;

/// <summary>A typed, strided read-only column borrowed from an admitted matrix allocation.</summary>
/// <remarks>No transposed storage or copied parameter values are created.</remarks>
internal readonly struct ReadOnlyMatrixColumn<StorageElement>
    where StorageElement : unmanaged
{
    private readonly ReadOnlyMemory<StorageElement> storage;
    private readonly int offset;
    private readonly int stride;

    internal ReadOnlyMatrixColumn(TensorView matrix, int column)
    {
        ArgumentNullException.ThrowIfNull(matrix);
        if (matrix.Shape.Rank != 2)
        {
            throw new DataTypeException("A read-only column requires a rank-two matrix.");
        }

        ArgumentOutOfRangeException.ThrowIfNegative(column);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual((ulong)column, matrix.Shape[1], nameof(column));
        storage = matrix.GetStorageArray<StorageElement>();
        offset = matrix.GetStorageIndex([0, (ulong)column]);
        stride = checked((int)matrix.StridesElements[0]);
        Count = checked((int)matrix.Shape[0]);
    }

    internal int Count { get; }

    internal StorageElement this[int row]
    {
        get
        {
            ArgumentOutOfRangeException.ThrowIfNegative(row);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(row, Count);
            return storage.Span[checked(offset + checked(row * stride))];
        }
    }
}
