using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Runner.Optimizer;

/// <summary>Adapts one immutable engine gradient registry to the optimizer-owned read port.</summary>
internal sealed class OptimizerGradientSourceAdapter : IOptimizerGradientSource
{
    private readonly OptimizerParameterGenerationId sourceParameterGenerationId;
    private readonly GradientRegistry registry;

    internal OptimizerGradientSourceAdapter(GradientRegistry registry)
    {
        this.registry = registry ?? throw new ArgumentNullException(nameof(registry));
        sourceParameterGenerationId = OptimizerParameterGenerationId.Parse(registry.SourceParameterGenerationId.Value);
    }

    int IOptimizerGradientSource.Count => registry.Count;

    OptimizerParameterGenerationId IOptimizerGradientSource.SourceParameterGenerationId => sourceParameterGenerationId;

    void IOptimizerGradientSource.CopyGradientBlock(int index, ulong elementOffset, Span<float> destination)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, registry.Count);
        TensorViewBlockCopy.Copy(registry[index].Tensor, elementOffset, destination, TensorViewBlockCopy.Gradient);
    }

    OptimizerRegistryEntryDescriptor IOptimizerGradientSource.GetDescriptor(int index)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, registry.Count);
        GradientRegistryEntry entry = registry[index];
        return new OptimizerRegistryEntryDescriptor(entry.Name, entry.Tensor.Shape);
    }
}
