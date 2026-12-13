using System;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Tests.Graph;
using Xunit;

namespace Kamerton.Educational.Tests.Matrix;

/// <summary>Checks logical bounds on borrowed contiguous neuron rows.</summary>
public sealed class WhenReadOnlyMatrixRowIsBorrowed
{
    /// <summary>Verifies an invalid row cannot alias an adjacent allocation region.</summary>
    [Theory]
    [InlineData(-1, Label = "negative-row")]
    [InlineData(2, Label = "row-past-height")]
    public void ShouldRefuseInvalidRowWhenTheViewIsCreated(int row)
    {
        // Given: An admitted two-by-three row-major matrix.
        TensorView matrix = EducationalGraphTestFixture.Binary32([1, 2, 3, 4, 5, 6], [2, 3]);

        // When: A row outside its logical extent is borrowed.
        ArgumentOutOfRangeException error = Assert.Throws<ArgumentOutOfRangeException>(() =>
            new ReadOnlyMatrixRow<float>(matrix, row)
        );

        // Then: The logical row coordinate is refused, before any flat memory slice is created.
        Assert.Equal("row", error.ParamName);
    }

    /// <summary>Verifies the row abstraction never silently gathers a strided column into new storage.</summary>
    [Fact]
    public void ShouldRefuseStridedRowWhenAContiguousRowIsRequested()
    {
        // Given: A transposed alias whose logical rows are physical columns.
        TensorView matrix = EducationalGraphTestFixture.Binary32([1, 2, 3, 4, 5, 6], [2, 3]).TransposeRankTwo();

        // When: That noncontiguous row is requested as a contiguous memory view.
        DataTypeException error = Assert.Throws<DataTypeException>(() => new ReadOnlyMatrixRow<float>(matrix, 0));

        // Then: The view refuses rather than copying or changing the parameter layout.
        Assert.Contains("unit column stride", error.Message, StringComparison.Ordinal);
    }
}
