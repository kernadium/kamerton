using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.DataType;

namespace Kamerton.Educational.Runner.Optimizer;

/// <summary>Shared validated fp32 block copy over contiguous row-major educational tensors.</summary>
internal static class TensorViewBlockCopy
{
    internal static readonly BlockCopyLabels Gradient = new("Gradient", "gradient");
    internal static readonly BlockCopyLabels Parameter = new("Parameter", "parameter");

    internal static void Copy(TensorView tensor, ulong elementOffset, Span<float> destination, BlockCopyLabels labels)
    {
        if (destination.IsEmpty)
        {
            throw new OptimizerException($"{labels.Capitalized} block destination must not be empty.");
        }

        if (
            tensor.ElementDType != ElementDType.Binary32
            || tensor.ViewClass != TensorViewClass.ContiguousZeroOffsetRowMajor
        )
        {
            throw new OptimizerException($"Engine {labels.Lowercase} storage must be contiguous row-major fp32.");
        }

        ulong endOffset;
        try
        {
            endOffset = checked(elementOffset + (ulong)destination.Length);
        }
        catch (OverflowException error)
        {
            throw new OptimizerException($"{labels.Capitalized} block range overflows uint64.", error);
        }

        if (endOffset > tensor.Shape.ElementCount)
        {
            throw new OptimizerException($"{labels.Capitalized} block range exceeds its tensor.");
        }

        int offset;
        try
        {
            offset = checked((int)elementOffset);
        }
        catch (OverflowException error)
        {
            throw new OptimizerException(
                $"{labels.Capitalized} block offset cannot be represented by this implementation.",
                error
            );
        }

        tensor.GetReadOnlyStorage<float>().Slice(offset, destination.Length).CopyTo(destination);
    }

    internal readonly record struct BlockCopyLabels(string Capitalized, string Lowercase);
}
