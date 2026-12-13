using System;
using System.Diagnostics.CodeAnalysis;
using System.Numerics;

namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>Detached exact fp32 widening and cohort projection for both native diagnostic adapters.</summary>
internal static class DiagnosticNumericEvidence
{
    internal static bool TryGet<TEvidence>(TEvidence?[] source, int index, [NotNullWhen(true)] out TEvidence? values)
        where TEvidence : class => TryGet((uint)index < (uint)source.Length ? source[index] : null, out values);

    internal static bool TryGet<TEvidence>(TEvidence? source, [NotNullWhen(true)] out TEvidence? values)
        where TEvidence : class
    {
        values = source;
        return values is not null;
    }

    internal static DiagnosticNumericMatrix Matrix<TStorage>(int rows, int columns, ReadOnlySpan<TStorage> source)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        double[] values = new double[source.Length];
        for (int index = 0; index < source.Length; index++)
        {
            values[index] = double.CreateChecked(source[index]);
        }
        return new DiagnosticNumericMatrix(rows, columns, values);
    }

    internal static DiagnosticNumericSeries Series(ReadOnlySpan<float> source)
    {
        double[] values = new double[source.Length];
        for (int index = 0; index < source.Length; index++)
        {
            values[index] = source[index];
        }
        return new DiagnosticNumericSeries(values);
    }

    internal static (DiagnosticNumericSeries First, DiagnosticNumericSeries Second) Products(
        int elementCount,
        ReadOnlySpan<float> firstBetaProducts,
        ReadOnlySpan<float> secondBetaProducts,
        Func<ulong, ulong> cohortOrdinal
    )
    {
        double[] firstBetaProduct = new double[elementCount];
        double[] secondBetaProduct = new double[elementCount];
        for (int elementIndex = 0; elementIndex < elementCount; elementIndex++)
        {
            int sourceIndex = checked((int)cohortOrdinal(checked((ulong)elementIndex)));
            firstBetaProduct[elementIndex] = firstBetaProducts[sourceIndex];
            secondBetaProduct[elementIndex] = secondBetaProducts[sourceIndex];
        }
        return (new DiagnosticNumericSeries(firstBetaProduct), new DiagnosticNumericSeries(secondBetaProduct));
    }
}
