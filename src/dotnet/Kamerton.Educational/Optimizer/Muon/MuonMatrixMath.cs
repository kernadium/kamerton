using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.DataTypes;

namespace Kamerton.Educational.Optimizer.Muon;

/// <summary>Ordered educational binary32 NS5; all destinations own independent storage.</summary>
internal static class MuonMatrixMath
{
    // Contract: NUMERICS-001 muon_optimizer_profile exact binary32 coefficient/floor words.
    private static readonly float CoefficientA = BitConverter.Int32BitsToSingle(0x405c72b0);
    private static readonly float CoefficientB = BitConverter.Int32BitsToSingle(unchecked((int)0xc098cccd));
    private static readonly float CoefficientC = BitConverter.Int32BitsToSingle(0x40020419);
    private static readonly float NormFloor = BitConverter.Int32BitsToSingle(0x33d6bf95);

    internal static float[] Orthogonalize(ReadOnlySpan<float> direction, int rows, int columns)
    {
        if (rows <= 0 || columns <= 0 || direction.Length != checked(rows * columns))
        {
            throw new OptimizerException("Muon direction matrix shape differs.");
        }
        bool zero = true;
        foreach (float value in direction)
        {
            DataTypeOperations.ValidateFinite(value, "Muon direction");
            zero &= value == 0.0F;
        }
        if (zero)
        {
            return new float[direction.Length];
        }
        bool transposed = rows > columns;
        float[] working = transposed ? Transpose(direction, rows, columns) : direction.ToArray();
        int orientedRows = Math.Min(rows, columns);
        int orientedColumns = Math.Max(rows, columns);
        Normalize(working);
        // Contract: exactly five complete quintic iterations, not an exact polar decomposition.
        for (int iteration = 0; iteration < 5; iteration++)
        {
            working = Iterate(working, orientedRows, orientedColumns);
        }
        return transposed ? Transpose(working, orientedRows, orientedColumns) : working;
    }

    private static void Normalize(Span<float> working)
    {
        float squaredNorm = 0.0F;
        foreach (float value in working)
        {
            float square = Binary32Arithmetic.Multiply(value, value, "Muon norm square");
            squaredNorm = Binary32Arithmetic.Add(squaredNorm, square, "Muon norm accumulation");
        }
        float norm = Binary32Arithmetic.SquareRoot(squaredNorm, "Muon norm");
        float divisor = Math.Max(norm, NormFloor);
        for (int element = 0; element < working.Length; element++)
        {
            working[element] = Binary32Arithmetic.Divide(working[element], divisor, "Muon normalized direction");
        }
    }

    private static float[] Iterate(float[] working, int orientedRows, int orientedColumns)
    {
        float[] gram = Multiply(
            working,
            Transpose(working, orientedRows, orientedColumns),
            orientedRows,
            orientedColumns,
            orientedRows
        );
        float[] gramSquared = Multiply(gram, gram, orientedRows, orientedRows, orientedRows);
        float[] polynomial = new float[gram.Length];
        for (int element = 0; element < polynomial.Length; element++)
        {
            float linear = Binary32Arithmetic.Multiply(CoefficientB, gram[element], "Muon linear Gram");
            float quadratic = Binary32Arithmetic.Multiply(CoefficientC, gramSquared[element], "Muon squared Gram");
            polynomial[element] = Binary32Arithmetic.Add(linear, quadratic, "Muon Gram polynomial");
        }
        float[] projected = Multiply(polynomial, working, orientedRows, orientedRows, orientedColumns);
        float[] next = new float[working.Length];
        for (int element = 0; element < next.Length; element++)
        {
            float retained = Binary32Arithmetic.Multiply(CoefficientA, working[element], "Muon retained iterate");
            next[element] = Binary32Arithmetic.Add(retained, projected[element], "Muon next iterate");
        }
        return next;
    }

    private static float[] Multiply(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right,
        int outputRows,
        int sharedDimension,
        int outputColumns
    )
    {
        float[] result = new float[checked(outputRows * outputColumns)];
        for (int outputRow = 0; outputRow < outputRows; outputRow++)
        {
            for (int outputColumn = 0; outputColumn < outputColumns; outputColumn++)
            {
                float sum = 0.0F;
                for (int shared = 0; shared < sharedDimension; shared++)
                {
                    float product = Binary32Arithmetic.Multiply(
                        left[(outputRow * sharedDimension) + shared],
                        right[(shared * outputColumns) + outputColumn],
                        "Muon matrix product"
                    );
                    sum = Binary32Arithmetic.Add(sum, product, "Muon matrix accumulation");
                }
                result[(outputRow * outputColumns) + outputColumn] = sum;
            }
        }
        return result;
    }

    private static float[] Transpose(ReadOnlySpan<float> source, int rows, int columns)
    {
        float[] result = new float[source.Length];
        for (int row = 0; row < rows; row++)
        {
            for (int column = 0; column < columns; column++)
            {
                result[(column * rows) + row] = source[(row * columns) + column];
            }
        }
        return result;
    }
}
