using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport;

/// <summary>Consumer-owned bounded read port over one immutable fp32 parameter generation.</summary>
internal interface IOptimizerParameterSource
{
    int Count { get; }

    OptimizerParameterGenerationId GenerationId { get; }

    OptimizerRegistryEntryDescriptor GetDescriptor(int index);

    void CopyParameterBlock(int index, ulong elementOffset, Span<float> destination);
}
