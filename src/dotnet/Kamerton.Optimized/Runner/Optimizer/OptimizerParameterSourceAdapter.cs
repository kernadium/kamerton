using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Engine.Parameter;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Runner.Optimizer;

/// <summary>Adapts dotnet_optimized's immutable primary parameters to its optimizer-owned bounded read port.</summary>
internal sealed class OptimizerParameterSourceAdapter : IOptimizerParameterSource
{
    private readonly OptimizerParameterGenerationId generationId;
    private readonly FloatTensor[] tensors;

    internal OptimizerParameterSourceAdapter(OptimizedParameterRegistry registry)
    {
        Registry = registry ?? throw new ArgumentNullException(nameof(registry));
        generationId = OptimizerParameterGenerationId.Parse(registry.ParameterGenerationId.Value);
        tensors = new FloatTensor[registry.Count];
        for (int index = 0; index < tensors.Length; index++)
        {
            OptimizedParameterEntry entry = registry[index];
            tensors[index] = entry.Tensor.BindDirectBinary32(entry.Name.CanonicalName);
        }
    }

    int IOptimizerParameterSource.Count => Registry.Count;

    internal OptimizedParameterRegistry Registry { get; }

    OptimizerParameterGenerationId IOptimizerParameterSource.GenerationId => generationId;

    OptimizerRegistryEntryDescriptor IOptimizerParameterSource.GetDescriptor(int index)
    {
        OptimizedParameterEntry entry = GetEntry(index);
        return new OptimizerRegistryEntryDescriptor(entry.Name, entry.Tensor.Descriptor.Shape);
    }

    void IOptimizerParameterSource.CopyParameterBlock(int index, ulong elementOffset, Span<float> destination)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, tensors.Length);
        FloatTensor tensor = tensors[index];
        ulong elementCount = tensor.Shape.ElementCount;
        // Subtraction after the offset bound avoids overflow for untrusted uint64 offsets.
        if (
            destination.IsEmpty
            || elementOffset > elementCount
            || (ulong)destination.Length > elementCount - elementOffset
        )
        {
            throw new OptimizerException("Parameter block must be nonempty and within its tensor.");
        }

        tensor.Values.Slice(checked((int)elementOffset), destination.Length).CopyTo(destination);
    }

    private OptimizedParameterEntry GetEntry(int index)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, Registry.Count);
        return Registry[index];
    }
}
