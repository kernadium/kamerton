using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine.Parameter;

namespace Kamerton.Educational.Runner.Optimizer;

/// <summary>Mechanically adapts one immutable engine registry to the optimizer-owned read port.</summary>
internal sealed class OptimizerParameterSourceAdapter : IOptimizerParameterSource
{
    private readonly OptimizerParameterGenerationId generationId;

    internal OptimizerParameterSourceAdapter(ParameterRegistry registry)
    {
        Registry = registry ?? throw new ArgumentNullException(nameof(registry));
        generationId = OptimizerParameterGenerationId.Parse(registry.ParameterGenerationId.Value);
    }

    internal ParameterRegistry Registry { get; }

    int IOptimizerParameterSource.Count => Registry.Count;

    OptimizerParameterGenerationId IOptimizerParameterSource.GenerationId => generationId;

    void IOptimizerParameterSource.CopyParameterBlock(int index, ulong elementOffset, Span<float> destination)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, Registry.Count);
        TensorViewBlockCopy.Copy(Registry[index].Tensor, elementOffset, destination, TensorViewBlockCopy.Parameter);
    }

    OptimizerRegistryEntryDescriptor IOptimizerParameterSource.GetDescriptor(int index)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, Registry.Count);
        ParameterRegistryEntry entry = Registry[index];
        return new OptimizerRegistryEntryDescriptor(entry.Name, entry.Tensor.Shape);
    }
}
