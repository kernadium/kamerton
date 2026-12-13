using System;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics.Formulas;

/// <summary>
/// Allocation-free binary64 diagnostic reductions over immutable snapshot matrices and series.
/// Column reductions traverse row-major storage directly without materializing per-neuron copies.
/// </summary>
internal static class DiagnosticReductions
{
    // Contract: exact fixed thresholds of the inspect diagnostics.
    internal const double ZeroAbsolute = 1.0E-8;
    internal const double NearZeroAbsolute = 1.0E-4;
    internal const double DeadZeroFraction = 0.99;
    internal const double HighErrorCorrelation = 0.5;
    internal const double SaturatedOpenMean = 0.99;
    internal const double SaturatedClosedMean = 0.01;
    internal const double WeightRatioEpsilon = 1.0E-12;

    /// <summary>Computes (mean, population std, min, max) for one activation column.</summary>
    internal static DiagnosticRawNumbers ActivationStatistics(
        DiagnosticFieldDefinition field,
        DiagnosticNumericMatrix matrix,
        int columnIndex
    )
    {
        DistributionSummary summary = SummarizeColumn(matrix, columnIndex);
        return new DiagnosticRawNumbers(
            field,
            [
                DiagnosticRawValue.Finite(summary.Mean),
                DiagnosticRawValue.Finite(summary.StandardDeviation),
                DiagnosticRawValue.Finite(summary.Minimum),
                DiagnosticRawValue.Finite(summary.Maximum),
            ]
        );
    }

    /// <summary>Computes (mean, population std, L2 norm) for one gradient column.</summary>
    internal static DiagnosticRawNumbers GradientStatistics(
        DiagnosticFieldDefinition field,
        DiagnosticNumericMatrix matrix,
        int columnIndex
    )
    {
        DistributionSummary summary = SummarizeColumn(matrix, columnIndex);
        return new DiagnosticRawNumbers(
            field,
            [
                DiagnosticRawValue.Finite(summary.Mean),
                DiagnosticRawValue.Finite(summary.StandardDeviation),
                DiagnosticRawValue.Finite(Math.Sqrt(summary.SquareSum)),
            ]
        );
    }

    /// <summary>Root mean square: sqrt((1 / n) * sum_i x_i^2).</summary>
    internal static double RootMeanSquare(DiagnosticNumericSeries values)
    {
        ArgumentNullException.ThrowIfNull(values);
        double squareSum = SumOfSquares(values, 0, values.Count);
        return Math.Sqrt(squareSum / values.Count);
    }

    /// <summary>Euclidean norm over slice [start, start + count): sqrt(sum_i x_i^2).</summary>
    internal static double L2Norm(DiagnosticNumericSeries values, int start, int count)
    {
        return Math.Sqrt(SumOfSquares(values, start, count));
    }

    /// <summary>Mean absolute magnitude over slice [start, start + count): (1 / count) * sum_i |x_i|.</summary>
    internal static double AbsoluteMean(DiagnosticNumericSeries values, int start, int count)
    {
        RequireRange(values, start, count);
        double absoluteSum = 0.0;
        for (int valueIndex = start; valueIndex < start + count; valueIndex++)
        {
            absoluteSum += Math.Abs(values[valueIndex]);
        }

        return absoluteSum / count;
    }

    /// <summary>Maximum absolute magnitude over slice [start, start + count): max_i |x_i|.</summary>
    internal static double AbsoluteMaximum(DiagnosticNumericSeries values, int start, int count)
    {
        RequireRange(values, start, count);
        double maximum = 0.0;
        for (int valueIndex = start; valueIndex < start + count; valueIndex++)
        {
            maximum = Math.Max(maximum, Math.Abs(values[valueIndex]));
        }

        return maximum;
    }

    /// <summary>
    /// Unsigned Pearson correlation |Cov(a, L) / (sigma_a * sigma_L)|, or 0 when either standard deviation is 0.
    /// </summary>
    internal static double ErrorCorrelation(
        DiagnosticNumericMatrix activation,
        int columnIndex,
        DiagnosticNumericSeries perSampleLoss
    )
    {
        RequireColumn(activation, columnIndex);
        ArgumentNullException.ThrowIfNull(perSampleLoss);
        if (activation.RowCount != perSampleLoss.Count)
        {
            throw new DiagnosticException("Diagnostic paired series have different extents.");
        }

        int columnCount = activation.ColumnCount;
        double activationSum = 0.0;
        for (int rowIndex = 0; rowIndex < activation.RowCount; rowIndex++)
        {
            activationSum += activation.Values[(rowIndex * columnCount) + columnIndex];
        }

        double activationMean = activationSum / activation.RowCount;
        double lossMean = Mean(perSampleLoss);
        double activationSquareSum = 0.0;
        double lossCenteredSquareSum = 0.0;
        double covariance = 0.0;
        for (int rowIndex = 0; rowIndex < activation.RowCount; rowIndex++)
        {
            double activationValue = activation.Values[(rowIndex * columnCount) + columnIndex];
            double centeredLoss = perSampleLoss[rowIndex] - lossMean;
            activationSquareSum += activationValue * activationValue;
            lossCenteredSquareSum += centeredLoss * centeredLoss;
            covariance += (activationValue - activationMean) * centeredLoss;
        }

        double count = activation.RowCount;
        double activationStandardDeviation = Math.Sqrt(
            Math.Max(0.0, (activationSquareSum / count) - (activationMean * activationMean))
        );
        double lossStandardDeviation = Math.Sqrt(lossCenteredSquareSum / count);
        covariance /= count;
        double denominator = activationStandardDeviation * lossStandardDeviation;
        return denominator == 0.0 ? 0.0 : Math.Abs(covariance / denominator);
    }

    /// <summary>Computes (fraction(z &gt; 0), mean(sigmoid(z))) over one gate-preactivation column.</summary>
    internal static (double OpenRate, double MeanSigmoid) GateRates(DiagnosticNumericMatrix gate, int columnIndex)
    {
        RequireColumn(gate, columnIndex);
        int columnCount = gate.ColumnCount;
        ulong openCount = 0;
        double sigmoidSum = 0.0;
        for (int rowIndex = 0; rowIndex < gate.RowCount; rowIndex++)
        {
            double value = gate.Values[(rowIndex * columnCount) + columnIndex];
            openCount += value > 0.0 ? 1UL : 0UL;
            sigmoidSum += Sigmoid(value);
        }

        double count = gate.RowCount;
        return (openCount / count, sigmoidSum / count);
    }

    /// <summary>Mean absolute value over one matrix column: (1 / rows) * sum_r |M[r, col]|.</summary>
    internal static double MeanAbsolute(DiagnosticNumericMatrix matrix, int columnIndex)
    {
        RequireColumn(matrix, columnIndex);
        int columnCount = matrix.ColumnCount;
        double absoluteSum = 0.0;
        for (int rowIndex = 0; rowIndex < matrix.RowCount; rowIndex++)
        {
            absoluteSum += Math.Abs(matrix.Values[(rowIndex * columnCount) + columnIndex]);
        }

        return absoluteSum / matrix.RowCount;
    }

    /// <summary>Fraction of column entries with strict inequality |M[r, col]| &lt; threshold.</summary>
    internal static double StrictAbsoluteFraction(DiagnosticNumericMatrix matrix, int columnIndex, double threshold)
    {
        RequireColumn(matrix, columnIndex);
        int columnCount = matrix.ColumnCount;
        ulong selectedCount = 0;
        for (int rowIndex = 0; rowIndex < matrix.RowCount; rowIndex++)
        {
            selectedCount += Math.Abs(matrix.Values[(rowIndex * columnCount) + columnIndex]) < threshold ? 1UL : 0UL;
        }

        return (double)selectedCount / matrix.RowCount;
    }

    /// <summary>Sum of squares over slice [start, start + count): sum_i x_i^2.</summary>
    internal static double SumOfSquares(DiagnosticNumericSeries values, int start, int count)
    {
        RequireRange(values, start, count);
        double squareSum = 0.0;
        for (int valueIndex = start; valueIndex < start + count; valueIndex++)
        {
            double value = values[valueIndex];
            squareSum += value * value;
        }

        return squareSum;
    }

    internal static void RequireColumn(DiagnosticNumericMatrix matrix, int columnIndex)
    {
        ArgumentNullException.ThrowIfNull(matrix);
        if (columnIndex < 0 || columnIndex >= matrix.ColumnCount)
        {
            throw new DiagnosticException("Diagnostic neuron is outside its signal matrix.");
        }
    }

    private static DistributionSummary SummarizeColumn(DiagnosticNumericMatrix matrix, int columnIndex)
    {
        RequireColumn(matrix, columnIndex);
        int columnCount = matrix.ColumnCount;
        double sum = 0.0;
        double squareSum = 0.0;
        double minimum = double.PositiveInfinity;
        double maximum = double.NegativeInfinity;
        for (int rowIndex = 0; rowIndex < matrix.RowCount; rowIndex++)
        {
            double value = matrix.Values[(rowIndex * columnCount) + columnIndex];
            sum += value;
            squareSum += value * value;
            minimum = Math.Min(minimum, value);
            maximum = Math.Max(maximum, value);
        }

        double mean = sum / matrix.RowCount;
        double variance = Math.Max(0.0, (squareSum / matrix.RowCount) - (mean * mean));
        return new DistributionSummary(mean, Math.Sqrt(variance), squareSum, minimum, maximum);
    }

    private static double Mean(DiagnosticNumericSeries values)
    {
        double sum = 0.0;
        for (int valueIndex = 0; valueIndex < values.Count; valueIndex++)
        {
            sum += values[valueIndex];
        }

        return sum / values.Count;
    }

    // Stable binary64 logistic function: 1 / (1 + exp(-x)) for x >= 0, exp(x) / (1 + exp(x)) for x < 0.
    private static double Sigmoid(double value)
    {
        if (value >= 0.0)
        {
            return 1.0 / (1.0 + Math.Exp(-value));
        }

        double exponential = Math.Exp(value);
        return exponential / (1.0 + exponential);
    }

    private static void RequireRange(DiagnosticNumericSeries values, int start, int count)
    {
        ArgumentNullException.ThrowIfNull(values);
        if (start < 0 || count <= 0 || start > values.Count - count)
        {
            throw new DiagnosticException("Diagnostic reduction range is outside its snapshot.");
        }
    }

    private readonly record struct DistributionSummary(
        double Mean,
        double StandardDeviation,
        double SquareSum,
        double Minimum,
        double Maximum
    );
}
