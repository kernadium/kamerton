using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport;

/// <summary>Consumer-owned bounded read port over one immutable fp32 gradient generation.</summary>
internal interface IOptimizerGradientSource
{
    /// <summary>Gets the total number of gradient tensors in this generation.</summary>
    int Count { get; }

    /// <summary>Gets the generation identity of the parameters these gradients were computed against.</summary>
    OptimizerParameterGenerationId SourceParameterGenerationId { get; }

    /// <summary>Gets the registry descriptor for the gradient at the specified index.</summary>
    /// <param name="index">The zero-based index of the gradient.</param>
    /// <returns>The optimizer registry entry descriptor.</returns>
    OptimizerRegistryEntryDescriptor GetDescriptor(int index);

    /// <summary>Copies a block of floating point gradient elements into the destination span.</summary>
    /// <param name="index">The zero-based index of the gradient.</param>
    /// <param name="elementOffset">The starting element offset within the gradient.</param>
    /// <param name="destination">The span to copy elements into.</param>
    void CopyGradientBlock(int index, ulong elementOffset, Span<float> destination);
}
