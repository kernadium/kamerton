using System;
using System.Collections.Generic;

namespace Kamerton.RunnerSupport;

/// <summary>One actual ordered operand and its authenticated identity, never parallel lists.</summary>
internal sealed record ForwardSequenceInput<TInput>(TInput Value, string Identity);

/// <summary>Backend-free bounded cyclic dispatch; prediction and its work witness remain engine-owned.</summary>
internal static class ForwardSequenceExecution
{
    internal static TOutput Predict<TInput, TOutput>(
        IReadOnlyList<ForwardSequenceInput<TInput>> inputs,
        int forwardCount,
        Func<TInput, string, TOutput> predict
    )
    {
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(predict);
        return
            inputs.Count is 0 or > ForwardSequenceContract.MaximumDistinctInputs
            || forwardCount < inputs.Count
            || forwardCount > ForwardSequenceContract.MaximumForwardCount
            ? throw new ArgumentException(
                "forward sequence requires a bounded nonempty input list and K <= count <= 4096."
            )
            : PredictRange(inputs, 0, forwardCount, predict);
    }

    internal static TOutput PredictRange<TInput, TOutput>(
        IReadOnlyList<ForwardSequenceInput<TInput>> inputs,
        int start,
        int count,
        Func<TInput, string, TOutput> predict
    )
    {
        ArgumentNullException.ThrowIfNull(inputs);
        ArgumentNullException.ThrowIfNull(predict);
        if (
            inputs.Count is 0 or > ForwardSequenceContract.MaximumDistinctInputs
            || start < 0
            || count < 1
            || count > ForwardSequenceContract.MaximumSessionWorkLimit - start
        )
        {
            throw new ArgumentException(
                "Ordinary forward range must fit its bounded input cycle and cumulative work domain."
            );
        }
        ForwardSequenceInput<TInput> first = inputs[start % inputs.Count];
        TOutput final = predict(first.Value, first.Identity);
        for (int index = 1; index < count; index++)
        {
            ForwardSequenceInput<TInput> input = inputs[(start + index) % inputs.Count];
            final = predict(input.Value, input.Identity);
        }
        return final;
    }
}
