using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport;

namespace Kamerton.Optimized.Optimizer.Cohort;

/// <summary>OPT-AGE-001 cohort ownership compiled for one exact parameter plan.</summary>
internal sealed partial class OptimizerCohortLayout
    : IOptimizerEngineCohortLayout<ParameterShapePlan, OptimizerCohortLayout>,
        IOptimizerCohortDimensions
{
    private readonly CohortAddress[] parameterAddresses;
    private readonly ulong blockStride;

    private OptimizerCohortLayout(
        CohortAddress[] parameterAddresses,
        ulong inputWidth,
        ulong modelWidth,
        ulong intermediateWidth,
        int blockCount,
        ulong outputWidth,
        ulong cohortCount,
        ulong blockStride
    )
    {
        this.parameterAddresses = parameterAddresses;
        this.blockStride = blockStride;
        InputWidth = inputWidth;
        ModelWidth = modelWidth;
        IntermediateWidth = intermediateWidth;
        BlockCount = blockCount;
        OutputWidth = outputWidth;
        CohortCount = cohortCount;
    }

    public int BlockCount { get; }

    internal ulong CohortCount { get; }
    ulong IOptimizerCohortDimensions.CohortCount => CohortCount;

    internal ulong InputWidth { get; }
    ulong IOptimizerCohortDimensions.InputWidth => InputWidth;

    public ulong IntermediateWidth { get; }

    internal ulong ModelWidth { get; }
    ulong IOptimizerCohortDimensions.ModelWidth => ModelWidth;

    internal ulong OutputWidth { get; }
    ulong IOptimizerCohortDimensions.OutputWidth => OutputWidth;

    public static OptimizerCohortLayout Create(ParameterShapePlan parameterPlan)
    {
        CohortDimensions dimensions = Describe(parameterPlan);
        CohortAddress[] addresses = CompileAddresses(
            parameterPlan,
            dimensions.ModelWidth,
            dimensions.InputWidth,
            dimensions.IntermediateWidth,
            dimensions.BlocksEnd,
            dimensions.OutputBase,
            dimensions.BlockStride
        );
        return new OptimizerCohortLayout(
            addresses,
            dimensions.InputWidth,
            dimensions.ModelWidth,
            dimensions.IntermediateWidth,
            dimensions.BlockCount,
            dimensions.OutputWidth,
            dimensions.CohortCount,
            dimensions.BlockStride
        );
    }

    internal static ulong CountCohorts(ParameterShapePlan parameterPlan)
    {
        return Describe(parameterPlan).CohortCount;
    }

    private static CohortDimensions Describe(ParameterShapePlan parameterPlan)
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
            ulong blockStride = checked(modelWidth + intermediateWidth);
            ulong blocksEnd = checked(modelWidth + checked((ulong)blockCount * blockStride));
            ulong outputBase = checked(blocksEnd + modelWidth);
            ulong cohortCount = checked(outputBase + outputWidth);
            return new CohortDimensions(
                inputWidth,
                modelWidth,
                intermediateWidth,
                blockCount,
                outputWidth,
                cohortCount,
                blockStride,
                blocksEnd,
                outputBase
            );
        }
        catch (OverflowException error)
        {
            throw new OptimizerException("Update-cohort count overflows uint64.", error);
        }
    }

    private readonly record struct CohortDimensions(
        ulong InputWidth,
        ulong ModelWidth,
        ulong IntermediateWidth,
        int BlockCount,
        ulong OutputWidth,
        ulong CohortCount,
        ulong BlockStride,
        ulong BlocksEnd,
        ulong OutputBase
    );

    internal ulong GetCohortOrdinal(int parameterIndex, ulong elementNumber)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(parameterIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(parameterIndex, parameterAddresses.Length);
        CohortAddress address = parameterAddresses[parameterIndex];
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(elementNumber, address.ElementCount);

        try
        {
            return address.Resolve(elementNumber);
        }
        catch (OverflowException error)
        {
            throw new OptimizerException("Update-cohort ordinal overflows uint64.", error);
        }
    }

    /// <summary>
    /// Materializes cohort ordinals for one contiguous parameter window without repeating
    /// descriptor-role dispatch for every element in the optimized transition path.
    /// </summary>
    internal void CopyCohortOrdinals(int parameterIndex, ulong elementOffset, Span<ulong> destination)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(parameterIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(parameterIndex, parameterAddresses.Length);
        CohortAddress address = parameterAddresses[parameterIndex];
        ulong windowEnd;
        try
        {
            windowEnd = checked(elementOffset + (ulong)destination.Length);
        }
        catch (OverflowException error)
        {
            throw new OptimizerException("Update-cohort window overflows uint64.", error);
        }

        if (windowEnd > address.ElementCount)
        {
            throw new ArgumentOutOfRangeException(
                nameof(destination),
                "Update-cohort window exceeds the parameter extent."
            );
        }

        try
        {
            address.CopyOrdinals(elementOffset, destination);
        }
        catch (OverflowException error)
        {
            throw new OptimizerException("Update-cohort ordinal overflows uint64.", error);
        }
    }

    public ulong GetIntermediateCohortOrdinal(int blockNumber, ulong intermediateIndex)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(blockNumber);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(blockNumber, BlockCount);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(intermediateIndex, IntermediateWidth);

        return checked(ModelWidth + checked((ulong)blockNumber * blockStride) + ModelWidth + intermediateIndex);
    }
}
