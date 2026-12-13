using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics;

/// <summary>Contiguous element slice owned by one diagnostic weight block.</summary>
internal readonly record struct WeightBlockRange(int Start, int Count);

/// <summary>Checked subject counts and weight-block ranges over engine-classified parameters.</summary>
internal static class DiagnosticSubjectLayout
{
    private const int MaximumSubjectCount = 1_000_000;
    private const ulong WeightBlockElementCount = 256;

    internal static int CountWeightBlocks(ulong elementCount, bool isMatrixWeight)
    {
        if (!isMatrixWeight)
        {
            return 1;
        }

        ulong count = checked((elementCount + WeightBlockElementCount - 1) / WeightBlockElementCount);
        return checked((int)count);
    }

    // Each engine checks the element extent first, then converts the ordinal under its own checked context.
    internal static WeightBlockRange GetWeightBlockRange(int elementCount, bool isMatrixWeight, uint blockOrdinal)
    {
        int blockCount = CountWeightBlocks(checked((ulong)elementCount), isMatrixWeight);
        if (blockOrdinal >= (uint)blockCount)
        {
            throw new DiagnosticException("Diagnostic weight-block ordinal is out of range.");
        }

        if (!isMatrixWeight)
        {
            return new WeightBlockRange(0, elementCount);
        }

        int start = checked((int)blockOrdinal * checked((int)WeightBlockElementCount));
        return new WeightBlockRange(start, Math.Min(checked((int)WeightBlockElementCount), elementCount - start));
    }

    internal static int RequireSubjectCount<TDescriptor>(
        ModelConfiguration configuration,
        IReadOnlyList<TDescriptor> parameters,
        Func<TDescriptor, int> countBlocks
    )
    {
        try
        {
            long total = checked(
                ((long)configuration.BlockCount * configuration.IntermediateWidth) + configuration.BlockCount + 1L
            );
            for (int parameterIndex = 0; parameterIndex < parameters.Count; parameterIndex++)
            {
                total = checked(total + countBlocks(parameters[parameterIndex]));
            }

            return total <= MaximumSubjectCount
                ? checked((int)total)
                : throw new DiagnosticException("Diagnostic subject roster exceeds its implementation resource bound.");
        }
        catch (OverflowException error)
        {
            throw new DiagnosticException("Diagnostic subject roster overflows checked arithmetic.", error);
        }
    }
}
