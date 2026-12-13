using System;
using System.Collections.Generic;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>Applies engine-owned reset replacements to one contiguous parameter block.</summary>
internal interface INeuronResetParameterBlockReplacer
{
    void ApplyReplacements(ulong elementOffset, Span<float> block);
}

/// <summary>Shared blockwise parameter streaming and update-cohort product reset mechanics.</summary>
internal static class NeuronResetParameterStreaming
{
    internal static void StreamParameter<TReplacer>(
        IOptimizerParameterBlockReader parameters,
        IOptimizerParameterBlockWriter transaction,
        int parameterIndex,
        ulong elementCount,
        TReplacer replacer,
        float[] scratch
    )
        where TReplacer : struct, INeuronResetParameterBlockReplacer
    {
        ArgumentNullException.ThrowIfNull(parameters);
        ArgumentNullException.ThrowIfNull(transaction);
        ArgumentNullException.ThrowIfNull(scratch);
        if (scratch.Length == 0)
        {
            throw new ArgumentException("Reset parameter scratch buffer must be nonempty.", nameof(scratch));
        }

        for (
            ulong elementOffset = 0;
            elementOffset < elementCount;
            elementOffset = checked(elementOffset + (ulong)scratch.Length)
        )
        {
            int count = checked((int)Math.Min((ulong)scratch.Length, elementCount - elementOffset));
            Span<float> block = scratch.AsSpan(0, count);
            parameters.CopyParameterBlock(parameterIndex, elementOffset, block);
            replacer.ApplyReplacements(elementOffset, block);
            transaction.WriteParameterBlock(parameterIndex, elementOffset, block);
        }
    }

    internal static UpdateCohortAgeState ResetCohortProducts(
        UpdateCohortAgeState current,
        IReadOnlyList<AuthenticatedNeuronResetSlice> slices
    )
    {
        ArgumentNullException.ThrowIfNull(current);
        ArgumentNullException.ThrowIfNull(slices);
        float[] first = current.FirstBetaProduct.ToArray();
        float[] second = current.SecondBetaProduct.ToArray();
        for (int sliceIndex = 0; sliceIndex < slices.Count; sliceIndex++)
        {
            int cohortIndex = checked((int)slices[sliceIndex].Selection.UpdateCohortOrdinal);
            first[cohortIndex] = 1.0F;
            second[cohortIndex] = 1.0F;
        }

        return UpdateCohortAgeState.CreateAuthenticated((ulong)first.Length, first, second, current.UpdateCount);
    }
}
