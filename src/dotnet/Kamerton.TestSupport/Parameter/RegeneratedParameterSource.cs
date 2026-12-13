using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.TestSupport.Parameter;

/// <summary>Test-only view of valid parameters under another generation identity, for join-check tests.</summary>
/// <param name="parameters">The valid parameters whose values and descriptors the view reads.</param>
/// <param name="generationId">The generation identity the view reports instead.</param>
internal sealed class RegeneratedParameterSource(
    IOptimizerParameterSource parameters,
    OptimizerParameterGenerationId generationId
) : IOptimizerParameterSource
{
    public int Count => parameters.Count;

    public OptimizerParameterGenerationId GenerationId => generationId;

    public OptimizerRegistryEntryDescriptor GetDescriptor(int index)
    {
        return parameters.GetDescriptor(index);
    }

    public void CopyParameterBlock(int index, ulong elementOffset, Span<float> destination)
    {
        parameters.CopyParameterBlock(index, elementOffset, destination);
    }
}
