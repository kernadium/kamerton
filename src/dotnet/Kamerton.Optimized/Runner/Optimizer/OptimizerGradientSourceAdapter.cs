using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Engine;
using Kamerton.OptimizerSupport;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Runner.Optimizer;

/// <summary>Exposes dotnet_optimized's immutable graph gradients through its optimizer-owned read port.</summary>
internal sealed class OptimizerGradientSourceAdapter : IOptimizerGradientSource
{
    private readonly OptimizedGradientRegistry registry;

    internal OptimizerGradientSourceAdapter(OptimizedGradientRegistry registry)
    {
        this.registry = registry ?? throw new ArgumentNullException(nameof(registry));
        SourceParameterGenerationId = OptimizerParameterGenerationId.Parse(registry.SourceParameterGenerationId.Value);
    }

    public int Count => registry.Count;

    public OptimizerParameterGenerationId SourceParameterGenerationId { get; }

    public OptimizerRegistryEntryDescriptor GetDescriptor(int index)
    {
        OptimizedGradientEntry entry = registry[index];
        return new OptimizerRegistryEntryDescriptor(entry.Name, entry.Tensor.Shape);
    }

    public void CopyGradientBlock(int index, ulong elementOffset, Span<float> destination)
    {
        FloatTensor tensor = registry[index].Tensor;
        ulong count = tensor.Shape.ElementCount;
        if (destination.IsEmpty || elementOffset > count || (ulong)destination.Length > count - elementOffset)
        {
            throw new OptimizerException("Gradient block must be nonempty and within its tensor.");
        }

        tensor.Values.Slice(checked((int)elementOffset), destination.Length).CopyTo(destination);
    }
}
