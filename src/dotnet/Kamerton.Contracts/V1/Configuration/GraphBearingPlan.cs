using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.Contracts.V1.Configuration;

/// <summary>Admitted bearing descriptors and dimensions; no cohort addresses or optimizer state.</summary>
internal sealed class GraphBearingPlan<TDescriptor>
    where TDescriptor : class, IGraphParameterMetadata
{
    private readonly BearingDescriptors descriptors;

    private GraphBearingPlan(BearingDescriptors descriptors, int blockCount)
    {
        this.descriptors = descriptors;
        BlockCount = blockCount;
    }

    internal int BlockCount { get; }
    internal ulong InputWidth => descriptors.InputProjection.Shape[1];
    internal ulong ModelWidth => descriptors.InputProjection.Shape[0];
    internal ulong IntermediateWidth => descriptors.FirstUpProjection.Shape[0];
    internal ulong OutputWidth => descriptors.OutputProjection.Shape[0];

    internal static GraphBearingPlan<TDescriptor> Admit(
        IReadOnlyList<TDescriptor> parameterPlan,
        int descriptorsPerBlock
    )
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        GraphParameterRegions regions = GraphParameterRegions.Admit(parameterPlan.Count, descriptorsPerBlock);
        int finalNormalizationIndex = regions.FinalNormalizationIndex;
        BearingDescriptors descriptors = new(
            parameterPlan[0],
            parameterPlan[2],
            parameterPlan[finalNormalizationIndex],
            parameterPlan[finalNormalizationIndex + 1],
            regions.HasOutputBias ? parameterPlan[^1] : null
        );
        RequireDescriptors(descriptors);
        ulong modelWidth = descriptors.InputProjection.Shape[0];
        _ = descriptors.InputProjection.Shape[1];
        _ = descriptors.FirstUpProjection.Shape[0];
        ulong outputWidth = descriptors.OutputProjection.Shape[0];
        RequireDimensions(descriptors, modelWidth, outputWidth);
        return new GraphBearingPlan<TDescriptor>(descriptors, regions.BlockCount);
    }

    private static void RequireDescriptors(BearingDescriptors descriptors)
    {
        if (
            HasInvalidCoreDescriptor(descriptors)
            || (
                descriptors.OutputBias is TDescriptor bias
                && (bias.GraphRole != GraphParameterRole.OutputProjectionBias || bias.Shape.Rank != 1)
            )
        )
        {
            throw new OptimizerException("Parameter plan has invalid OPT-AGE-001 bearing descriptors.");
        }
    }

    private static bool HasInvalidCoreDescriptor(BearingDescriptors descriptors)
    {
        return descriptors.InputProjection.GraphRole != GraphParameterRole.InputProjectionWeight
            || descriptors.InputProjection.Shape.Rank != 2
            || descriptors.FirstUpProjection.GraphRole != GraphParameterRole.BlockUpProjectionWeight
            || descriptors.FirstUpProjection.BlockOrdinal != 0
            || descriptors.FirstUpProjection.Shape.Rank != 2
            || descriptors.FinalNormalization.GraphRole != GraphParameterRole.FinalNormalizationScale
            || descriptors.FinalNormalization.Shape.Rank != 1
            || descriptors.OutputProjection.GraphRole != GraphParameterRole.OutputProjectionWeight
            || descriptors.OutputProjection.Shape.Rank != 2;
    }

    private static void RequireDimensions(BearingDescriptors descriptors, ulong modelWidth, ulong outputWidth)
    {
        if (
            descriptors.FirstUpProjection.Shape[1] != modelWidth
            || descriptors.FinalNormalization.Shape[0] != modelWidth
            || descriptors.OutputProjection.Shape[1] != modelWidth
            || (descriptors.OutputBias is TDescriptor bias && bias.Shape[0] != outputWidth)
        )
        {
            throw new OptimizerException("Parameter plan has inconsistent OPT-AGE-001 dimensions.");
        }
    }

    private readonly record struct BearingDescriptors(
        TDescriptor InputProjection,
        TDescriptor FirstUpProjection,
        TDescriptor FinalNormalization,
        TDescriptor OutputProjection,
        TDescriptor? OutputBias
    );
}
