using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Xunit;

namespace Kamerton.Educational.Tests.Matrix;

/// <summary>Verifies typed neuron-column prerequisites without changing parameter layout.</summary>
public sealed class WhenReadOnlyMatrixColumnIsBorrowed
{
    /// <summary>Verifies the down-column reading leaves the matrix's row-major words untouched.</summary>
    [Fact]
    public void ShouldReadStridedValuesWhenBinary32ColumnIsBorrowed()
    {
        // Given: A two-by-three immutable row-major parameter matrix.
        TensorView matrix = TensorView.CopyFrom<float>(
            [1, 2, 3, 4, 5, 6],
            new TensorShape([2, 3]),
            ElementDType.Binary32
        );

        // When: Its middle column is borrowed without a transpose or new numeric allocation.
        ReadOnlyMatrixColumn<float> column = new(matrix, 1);

        // Then: The column names the exact stored words and the original layout remains unchanged.
        Assert.Equal(2, column.Count);
        Assert.Equal(2.0F, column[0]);
        Assert.Equal(5.0F, column[1]);
        Assert.Equal([1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F], matrix.GetReadOnlyStorage<float>().ToArray());
    }

    /// <summary>Verifies BF16 words remain properly typed rather than widened in view storage.</summary>
    [Fact]
    public void ShouldRetainTypedWordsWhenBFloat16ColumnIsBorrowed()
    {
        // Given: A BF16 matrix carrying exact one and two words in its last column.
        TensorView matrix = TensorView.CopyFrom<BFloat16>(
            [default, BitConverter.UInt16BitsToBFloat16(0x3F80), default, BitConverter.UInt16BitsToBFloat16(0x4000)],
            new TensorShape([2, 2]),
            ElementDType.BFloat16
        );

        // When: The last column is read using its exact storage type.
        ReadOnlyMatrixColumn<BFloat16> column = new(matrix, 1);

        // Then: No conversion or alternate physical grouping changes the retained words.
        Assert.Equal(0x3F80, BitConverter.BFloat16ToUInt16Bits(column[0]));
        Assert.Equal(0x4000, BitConverter.BFloat16ToUInt16Bits(column[1]));
        Assert.Throws<DataTypeException>(() => new ReadOnlyMatrixColumn<float>(matrix, 1));
    }

    /// <summary>Verifies invalid columns cannot alias a following matrix row.</summary>
    [Theory]
    [InlineData(-1, Label = "negative_column")]
    [InlineData(2, Label = "column_past_width")]
    public void ShouldRefuseInvalidColumnWhenViewIsCreated(int column)
    {
        // Given: An admitted two-by-two matrix with separately bounded column coordinates.
        TensorView matrix = TensorView.CopyFrom<float>([1, 2, 3, 4], new TensorShape([2, 2]), ElementDType.Binary32);

        // When: A column outside its logical dimension is borrowed.
        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(() =>
            new ReadOnlyMatrixColumn<float>(matrix, column)
        );

        // Then: The column coordinate, not a flattened allocation index, is refused.
        Assert.Equal("column", error.ParamName);
    }

    /// <summary>Verifies both ends of the borrowed column remain bounded.</summary>
    [Theory]
    [InlineData(-1, Label = "negative_row")]
    [InlineData(2, Label = "row_past_height")]
    public void ShouldRefuseInvalidRowWhenColumnElementIsRead(int row)
    {
        // Given: A valid column borrowed from a two-by-two matrix.
        TensorView matrix = TensorView.CopyFrom<float>([1, 2, 3, 4], new TensorShape([2, 2]), ElementDType.Binary32);
        ReadOnlyMatrixColumn<float> column = new(matrix, 1);

        // When: A row outside that column's logical extent is read.
        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(() => column[row]);

        // Then: An out-of-bounds row never reads another stored tensor element.
        Assert.Equal("row", error.ParamName);
    }
}
