using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Diagnostics.CodeAnalysis;

namespace Kamerton.Contracts.V1.Diagnostics;

internal enum DiagnosticNeuronSignal
{
    Activation,
    Gradient,
    GatePreactivation,
}

internal enum DiagnosticLayerSignal
{
    Activation,
    ActivationGradient,
}

/// <summary>Immutable finite binary64 series used only as a read-only diagnostic snapshot.</summary>
internal sealed class DiagnosticNumericSeries
{
    private readonly ReadOnlyCollection<double> values;

    internal DiagnosticNumericSeries(ReadOnlySpan<double> values)
    {
        if (values.IsEmpty)
        {
            throw new DiagnosticException("Diagnostic snapshot series must be nonempty.");
        }

        double[] captured = values.ToArray();
        foreach (double value in captured)
        {
            if (!double.IsFinite(value))
            {
                throw new DiagnosticException("Diagnostic snapshot values must be finite.");
            }
        }

        this.values = Array.AsReadOnly(captured);
    }

    internal int Count => values.Count;

    internal double this[int index] => values[index];

    internal IReadOnlyList<double> Values => values;
}

/// <summary>Immutable row-major matrix snapshot with explicit logical extents.</summary>
internal sealed class DiagnosticNumericMatrix
{
    internal DiagnosticNumericMatrix(int rowCount, int columnCount, ReadOnlySpan<double> values)
    {
        if (rowCount <= 0 || columnCount <= 0 || values.Length != checked(rowCount * columnCount))
        {
            throw new DiagnosticException("Diagnostic matrix values must match positive row-major extents.");
        }

        Values = new DiagnosticNumericSeries(values);
        RowCount = rowCount;
        ColumnCount = columnCount;
    }

    internal int ColumnCount { get; }

    internal int RowCount { get; }

    internal DiagnosticNumericSeries Values { get; }

    internal double GetValue(int rowIndex, int columnIndex)
    {
        _ =
            (uint)rowIndex < (uint)RowCount && (uint)columnIndex < (uint)ColumnCount
                ? true
                : throw new DiagnosticException("Diagnostic matrix coordinate is outside its snapshot.");

        return Values[checked((rowIndex * ColumnCount) + columnIndex)];
    }
}

/// <summary>Raw optimizer inputs for one parameter; diagnostics owns every formula over them.</summary>
internal sealed class DiagnosticOptimizerParameterSnapshot
{
    internal DiagnosticOptimizerParameterSnapshot(
        DiagnosticNumericSeries firstMoment,
        DiagnosticNumericSeries secondMoment,
        DiagnosticNumericSeries firstBetaProduct,
        DiagnosticNumericSeries secondBetaProduct,
        bool usesBlockwiseQ8
    )
    {
        FirstMoment = firstMoment ?? throw new ArgumentNullException(nameof(firstMoment));
        SecondMoment = secondMoment ?? throw new ArgumentNullException(nameof(secondMoment));
        FirstBetaProduct = firstBetaProduct ?? throw new ArgumentNullException(nameof(firstBetaProduct));
        SecondBetaProduct = secondBetaProduct ?? throw new ArgumentNullException(nameof(secondBetaProduct));
        int elementCount = FirstMoment.Count;
        _ =
            SecondMoment.Count == elementCount
            && FirstBetaProduct.Count == elementCount
            && SecondBetaProduct.Count == elementCount
                ? true
                : throw new DiagnosticException(
                    "Diagnostic optimizer inputs must have one value per parameter element."
                );
        for (int elementIndex = 0; elementIndex < elementCount; elementIndex++)
        {
            if (SecondMoment[elementIndex] < 0.0)
            {
                throw new DiagnosticException("Diagnostic second moments must be nonnegative.");
            }

            _ =
                FirstBetaProduct[elementIndex] is >= 0.0 and <= 1.0
                && SecondBetaProduct[elementIndex] is >= 0.0 and <= 1.0
                    ? true
                    : throw new DiagnosticException(
                        "Diagnostic cohort beta products must be in the closed unit interval."
                    );
        }

        UsesBlockwiseQ8 = usesBlockwiseQ8;
    }

    internal DiagnosticNumericSeries FirstBetaProduct { get; }

    internal DiagnosticNumericSeries FirstMoment { get; }

    internal DiagnosticNumericSeries SecondBetaProduct { get; }

    internal DiagnosticNumericSeries SecondMoment { get; }

    internal bool UsesBlockwiseQ8 { get; }
}

/// <summary>Narrow read-only engine evidence port; diagnostics owns every reduction over it.</summary>
internal interface IReadOnlyDiagnosticEngineSnapshot
{
    string ConfigurationSha256 { get; }

    string ParameterGenerationId { get; }

    string SnapshotIdentitySha256 { get; }

    bool TryGetParameterGradient(int parameterIndex, [NotNullWhen(true)] out DiagnosticNumericSeries? values);

    bool TryGetPerSampleLosses([NotNullWhen(true)] out DiagnosticNumericSeries? values);

    bool TryGetLayerSignal(
        int layerOrdinal,
        DiagnosticLayerSignal signal,
        [NotNullWhen(true)] out DiagnosticNumericMatrix? values
    );

    bool TryGetNeuronSignal(
        int blockNumber,
        DiagnosticNeuronSignal signal,
        [NotNullWhen(true)] out DiagnosticNumericMatrix? values
    );

    bool TryGetParameter(int parameterIndex, [NotNullWhen(true)] out DiagnosticNumericSeries? values);
}

/// <summary>Narrow read-only optimizer evidence port with decoded logical moment values.</summary>
internal interface IReadOnlyDiagnosticOptimizerSnapshot
{
    string ConfigurationSha256 { get; }

    string OptimizerVariantId { get; }

    string ParameterGenerationId { get; }

    string SnapshotIdentitySha256 { get; }

    bool TryGetFirstMomentCodebook([NotNullWhen(true)] out DiagnosticNumericSeries? values);

    bool TryGetParameterState(int parameterIndex, [NotNullWhen(true)] out DiagnosticOptimizerParameterSnapshot? values);
}
