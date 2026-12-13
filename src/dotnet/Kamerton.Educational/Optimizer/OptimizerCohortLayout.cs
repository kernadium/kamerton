using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer;

/// <summary>OPT-AGE-001 cohort ownership derived from one exact parameter plan.</summary>
internal sealed class OptimizerCohortLayout
    : IOptimizerEngineCohortLayout<ParameterShapePlan, OptimizerCohortLayout>,
        IOptimizerCohortDimensions
{
    private readonly ParameterShapePlan parameterPlan;
    private readonly CohortDimensions dimensions;

    private OptimizerCohortLayout(ParameterShapePlan parameterPlan, CohortDimensions dimensions)
    {
        this.parameterPlan = parameterPlan;
        this.dimensions = dimensions;
    }

    public int BlockCount => dimensions.BlockCount;

    internal ulong CohortCount => dimensions.CohortCount;
    ulong IOptimizerCohortDimensions.CohortCount => dimensions.CohortCount;

    internal ulong InputWidth => dimensions.InputWidth;
    ulong IOptimizerCohortDimensions.InputWidth => dimensions.InputWidth;

    public ulong IntermediateWidth => dimensions.IntermediateWidth;

    internal ulong ModelWidth => dimensions.ModelWidth;
    ulong IOptimizerCohortDimensions.ModelWidth => dimensions.ModelWidth;

    internal ulong OutputWidth => dimensions.OutputWidth;
    ulong IOptimizerCohortDimensions.OutputWidth => dimensions.OutputWidth;

    // Only Create admits this all-value shape product; its zero default is not a validated layout.
    private readonly record struct CohortDimensions(
        ulong InputWidth,
        ulong ModelWidth,
        ulong IntermediateWidth,
        int BlockCount,
        ulong OutputWidth,
        ulong CohortCount
    );

    public static OptimizerCohortLayout Create(ParameterShapePlan parameterPlan)
    {
        GraphBearingPlan<ParameterShapeDescriptor> admitted = GraphBearingPlan<ParameterShapeDescriptor>.Admit(
            parameterPlan,
            ParameterShapePlan.DescriptorsPerBlock
        );
        int blockCount = admitted.BlockCount;
        ulong modelWidth = admitted.ModelWidth;
        ulong inputWidth = admitted.InputWidth;
        ulong intermediateWidth = admitted.IntermediateWidth;
        ulong outputWidth = admitted.OutputWidth;

        try
        {
            ulong cohortCount = checked(
                checked(2UL * modelWidth)
                + checked((ulong)blockCount * checked(modelWidth + intermediateWidth))
                + outputWidth
            );
            return new OptimizerCohortLayout(
                parameterPlan,
                new CohortDimensions(inputWidth, modelWidth, intermediateWidth, blockCount, outputWidth, cohortCount)
            );
        }
        catch (OverflowException error)
        {
            throw new OptimizerException("Update-cohort count overflows uint64.", error);
        }
    }

    internal ulong GetCohortOrdinal(int parameterIndex, ulong elementNumber)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(
            elementNumber,
            parameterPlan[parameterIndex].Shape.ElementCount
        );
        return Describe(parameterIndex).GetOrdinal(elementNumber);
    }

    public ulong GetIntermediateCohortOrdinal(int blockNumber, ulong intermediateIndex)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(blockNumber);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(blockNumber, BlockCount);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(intermediateIndex, IntermediateWidth);

        return checked(
            ModelWidth
            + checked((ulong)blockNumber * checked(ModelWidth + IntermediateWidth))
            + ModelWidth
            + intermediateIndex
        );
    }

    /// <summary>Specializes the existing cohort formula once for one complete parameter tensor.</summary>
    internal UpdateCohortMap Describe(int parameterIndex)
    {
        ParameterShapeDescriptor descriptor = parameterPlan[parameterIndex];
        try
        {
            return Describe(descriptor);
        }
        catch (OverflowException error)
        {
            throw new OptimizerException("Update-cohort ordinal overflows uint64.", error);
        }
    }

    private UpdateCohortMap Describe(ParameterShapeDescriptor descriptor)
    {
        ulong count = descriptor.Shape.ElementCount;
        ulong blocksEnd = checked(ModelWidth + checked((ulong)BlockCount * checked(ModelWidth + IntermediateWidth)));
        ulong outputBase = checked(ModelWidth + blocksEnd);
        ulong blockBase = descriptor.BlockOrdinal is int blockOrdinal
            ? checked(ModelWidth + checked((ulong)blockOrdinal * checked(ModelWidth + IntermediateWidth)))
            : 0UL;
        return descriptor.GraphRole switch
        {
            GraphParameterRole.InputProjectionWeight => new UpdateCohortMap.Rows(count, 0, InputWidth),
            GraphParameterRole.BlockNormalizationScale => new UpdateCohortMap.Consecutive(count, blockBase),
            GraphParameterRole.BlockUpProjectionWeight or GraphParameterRole.BlockGateProjectionWeight =>
                new UpdateCohortMap.Rows(count, checked(blockBase + ModelWidth), ModelWidth),
            GraphParameterRole.BlockDownProjectionWeight => new UpdateCohortMap.Columns(
                count,
                checked(blockBase + ModelWidth),
                IntermediateWidth
            ),
            GraphParameterRole.FinalNormalizationScale => new UpdateCohortMap.Consecutive(count, blocksEnd),
            GraphParameterRole.OutputProjectionWeight => new UpdateCohortMap.Rows(count, outputBase, ModelWidth),
            GraphParameterRole.OutputProjectionBias => new UpdateCohortMap.Consecutive(count, outputBase),
            _ => throw new OptimizerException("Parameter role is outside the closed GRAPH-001 registry."),
        };
    }
}
