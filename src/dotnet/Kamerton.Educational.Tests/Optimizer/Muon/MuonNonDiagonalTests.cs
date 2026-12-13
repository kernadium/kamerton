using System;
using Kamerton.Educational.Optimizer.Muon;
using Xunit;

namespace Kamerton.Educational.Tests.Optimizer.Muon;

/// <summary>Rectangular non-diagonal NS5 is checked by independently indexed binary64/R32 scalar stores.</summary>
public sealed class MuonNonDiagonalTests
{
    /// <summary>
    /// Neither transpose direction nor off-diagonal matrix products can hide behind a rank-one oracle.
    /// </summary>
    /// <param name="rows">Original row count.</param>
    /// <param name="columns">Original column count.</param>
    [Theory]
    [InlineData(2, 3, Label = "wide-nondiagonal")]
    [InlineData(3, 2, Label = "tall-nondiagonal")]
    [InlineData(2, 2, Label = "square-nondiagonal")]
    public void ShouldMatchIndependentScalarStoresWhenEveryGramEntryParticipates(int rows, int columns)
    {
        // Given: a non-diagonal original-shape matrix with mixed signs and no aliasing.
        float[] direction = new float[rows * columns];
        for (int index = 0; index < direction.Length; index++)
        {
            direction[index] = (index % 2 == 0 ? 1.0F : -1.0F) * (index + 1);
        }
        float[] expected = ScalarOracle(direction, rows, columns);
        // When: the engine executes its real orientation, row-major reductions and five materialized steps.
        float[] observed = MuonMatrixMath.Orthogonalize(direction, rows, columns);
        // Then: every output word equals the independent scalar path without a golden or tolerance.
        Assert.Equal(
            Array.ConvertAll(expected, BitConverter.SingleToInt32Bits),
            Array.ConvertAll(observed, BitConverter.SingleToInt32Bits)
        );
    }

    private static float[] ScalarOracle(float[] original, int rows, int columns)
    {
        bool transpose = rows > columns;
        int height = Math.Min(rows, columns);
        int width = Math.Max(rows, columns);
        float[,] oriented = new float[height, width];
        float squared = 0.0F;
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                float value = original[transpose ? (column * columns) + row : (row * columns) + column];
                oriented[row, column] = value;
                squared = (float)((double)squared + (float)((double)value * value));
            }
        }
        float divisor = Math.Max((float)Math.Sqrt(squared), BitConverter.Int32BitsToSingle(0x33d6bf95));
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                oriented[row, column] = (float)((double)oriented[row, column] / divisor);
            }
        }
        for (int iteration = 0; iteration < 5; iteration++)
        {
            Iterate(oriented);
        }
        float[] result = new float[original.Length];
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                result[transpose ? (column * columns) + row : (row * columns) + column] = oriented[row, column];
            }
        }
        return result;
    }

    private static void Iterate(float[,] oriented)
    {
        int height = oriented.GetLength(0);
        int width = oriented.GetLength(1);
        float[,] gram = new float[height, height];
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < height; column++)
            {
                for (int shared = 0; shared < width; shared++)
                {
                    gram[row, column] = (float)(
                        (double)gram[row, column] + (float)((double)oriented[row, shared] * oriented[column, shared])
                    );
                }
            }
        }
        float[,] polynomial = Product(gram, gram);
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < height; column++)
            {
                polynomial[row, column] = (float)(
                    (double)(float)(-4.775000095367432 * gram[row, column])
                    + (float)(2.0315001010894775 * polynomial[row, column])
                );
            }
        }
        float[,] projected = Product(polynomial, oriented);
        for (int row = 0; row < height; row++)
        {
            for (int column = 0; column < width; column++)
            {
                oriented[row, column] = (float)(
                    (double)(float)(3.444499969482422 * oriented[row, column]) + projected[row, column]
                );
            }
        }
    }

    private static float[,] Product(float[,] left, float[,] right)
    {
        float[,] result = new float[left.GetLength(0), right.GetLength(1)];
        for (int row = 0; row < result.GetLength(0); row++)
        {
            for (int column = 0; column < result.GetLength(1); column++)
            {
                for (int shared = 0; shared < left.GetLength(1); shared++)
                {
                    result[row, column] = (float)(
                        (double)result[row, column] + (float)((double)left[row, shared] * right[shared, column])
                    );
                }
            }
        }
        return result;
    }
}
