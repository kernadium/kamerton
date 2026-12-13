using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.RandomNumberGeneration;
using Kamerton.RandomNumberGeneration;

namespace Kamerton.Educational.Engine.Neurons;

/// <summary>Identifies one explicit block-intermediate neuron-reset generation.</summary>
internal sealed record NeuronResetSliceAddress(int BlockNumber, int IntermediateIndex, int NeuronResetGeneration);

/// <summary>Owns one complete, privately materialized reset-weight candidate.</summary>
internal sealed class NeuronResetWeightSlices
{
    private readonly float[] downProjectionColumn;
    private readonly float[] gateProjectionRow;
    private readonly float[] upProjectionRow;

    internal NeuronResetWeightSlices(
        NeuronResetSliceAddress sliceAddress,
        float[] upProjectionRow,
        float[] gateProjectionRow,
        float[] downProjectionColumn
    )
        : this(sliceAddress, upProjectionRow, gateProjectionRow, downProjectionColumn, takeOwnership: false) { }

    private NeuronResetWeightSlices(
        NeuronResetSliceAddress sliceAddress,
        float[] upProjectionRow,
        float[] gateProjectionRow,
        float[] downProjectionColumn,
        bool takeOwnership
    )
    {
        SliceAddress = sliceAddress ?? throw new ArgumentNullException(nameof(sliceAddress));
        this.upProjectionRow = upProjectionRow is null
            ? throw new ArgumentNullException(nameof(upProjectionRow))
            : Capture(upProjectionRow, takeOwnership);
        this.gateProjectionRow = gateProjectionRow is null
            ? throw new ArgumentNullException(nameof(gateProjectionRow))
            : Capture(gateProjectionRow, takeOwnership);
        this.downProjectionColumn = downProjectionColumn is null
            ? throw new ArgumentNullException(nameof(downProjectionColumn))
            : Capture(downProjectionColumn, takeOwnership);
    }

    internal ReadOnlySpan<float> DownProjectionColumn => downProjectionColumn;

    internal ReadOnlySpan<float> GateProjectionRow => gateProjectionRow;

    internal NeuronResetSliceAddress SliceAddress { get; }

    internal ReadOnlySpan<float> UpProjectionRow => upProjectionRow;

    internal static NeuronResetWeightSlices TakeOwnership(
        NeuronResetSliceAddress sliceAddress,
        float[] upProjectionRow,
        float[] gateProjectionRow,
        float[] downProjectionColumn
    )
    {
        return new NeuronResetWeightSlices(
            sliceAddress,
            upProjectionRow,
            gateProjectionRow,
            downProjectionColumn,
            takeOwnership: true
        );
    }

    private static float[] Capture(float[] source, bool takeOwnership)
    {
        return takeOwnership ? source : (float[])source.Clone();
    }
}

/// <summary>Builds all three PRNG-owned neuron-reset slices before exposing any result.</summary>
internal static class NeuronResetWeightMaterializer
{
    internal static NeuronResetWeightSlices Materialize(
        ModelConfiguration modelConfiguration,
        ulong parameterSeed,
        NeuronResetSliceAddress sliceAddress,
        INormalMath normalMath
    )
    {
        ArgumentNullException.ThrowIfNull(modelConfiguration);
        ArgumentNullException.ThrowIfNull(sliceAddress);
        ArgumentNullException.ThrowIfNull(normalMath);
        ValidateCoordinate(modelConfiguration, sliceAddress);

        ParameterShapePlan plan = ParameterShapePlan.Create(modelConfiguration);
        int blockStart = checked(1 + (ParameterShapePlan.DescriptorsPerBlock * sliceAddress.BlockNumber));
        ParameterShapeDescriptor upProjection = plan[blockStart + 1];
        ParameterShapeDescriptor gateProjection = plan[blockStart + 2];
        ParameterShapeDescriptor downProjection = plan[blockStart + 3];

        float[] upProjectionRow = MaterializeRow(
            modelConfiguration,
            parameterSeed,
            sliceAddress,
            upProjection,
            normalMath
        );
        float[] gateProjectionRow = MaterializeRow(
            modelConfiguration,
            parameterSeed,
            sliceAddress,
            gateProjection,
            normalMath
        );
        float[] downProjectionColumn = MaterializeColumn(
            modelConfiguration,
            parameterSeed,
            sliceAddress,
            downProjection,
            normalMath
        );

        return NeuronResetWeightSlices.TakeOwnership(
            sliceAddress,
            upProjectionRow,
            gateProjectionRow,
            downProjectionColumn
        );
    }

    private static float[] MaterializeRow(
        ModelConfiguration modelConfiguration,
        ulong parameterSeed,
        NeuronResetSliceAddress sliceAddress,
        ParameterShapeDescriptor descriptor,
        INormalMath normalMath
    )
    {
        float[] values = Allocate(modelConfiguration.ModelWidth);
        ulong randomMatrixOrdinal = ParameterInitializationAddress.GetRandomMatrixOrdinal(
            modelConfiguration,
            descriptor
        );
        float scale = ParameterInitializationScale.GetEffectiveScale(modelConfiguration, descriptor);
        ulong rowOffset = checked((ulong)sliceAddress.IntermediateIndex * (ulong)modelConfiguration.ModelWidth);
        for (int modelIndex = 0; modelIndex < values.Length; modelIndex++)
        {
            ulong elementIndex = checked(rowOffset + (ulong)modelIndex);
            values[modelIndex] =
                NeuronResetNormalSampler.Convert(
                    parameterSeed,
                    sliceAddress.NeuronResetGeneration,
                    randomMatrixOrdinal,
                    elementIndex,
                    normalMath
                ) * scale;
        }

        return values;
    }

    private static float[] MaterializeColumn(
        ModelConfiguration modelConfiguration,
        ulong parameterSeed,
        NeuronResetSliceAddress sliceAddress,
        ParameterShapeDescriptor descriptor,
        INormalMath normalMath
    )
    {
        float[] values = Allocate(modelConfiguration.ModelWidth);
        ulong randomMatrixOrdinal = ParameterInitializationAddress.GetRandomMatrixOrdinal(
            modelConfiguration,
            descriptor
        );
        float scale = ParameterInitializationScale.GetEffectiveScale(modelConfiguration, descriptor);
        for (int modelIndex = 0; modelIndex < values.Length; modelIndex++)
        {
            ulong elementIndex = checked(
                ((ulong)modelIndex * (ulong)modelConfiguration.IntermediateWidth)
                + (ulong)sliceAddress.IntermediateIndex
            );
            values[modelIndex] =
                NeuronResetNormalSampler.Convert(
                    parameterSeed,
                    sliceAddress.NeuronResetGeneration,
                    randomMatrixOrdinal,
                    elementIndex,
                    normalMath
                ) * scale;
        }

        return values;
    }

    private static void ValidateCoordinate(ModelConfiguration modelConfiguration, NeuronResetSliceAddress sliceAddress)
    {
        if (sliceAddress.BlockNumber < 0 || sliceAddress.BlockNumber >= modelConfiguration.BlockCount)
        {
            throw new RandomInputException(
                "Block number is outside the configuration-owned neuron-reset domain.",
                nameof(sliceAddress)
            );
        }

        if (
            sliceAddress.IntermediateIndex < 0
            || sliceAddress.IntermediateIndex >= modelConfiguration.IntermediateWidth
        )
        {
            throw new RandomInputException(
                "Intermediate index is outside the configuration-owned neuron-reset domain.",
                nameof(sliceAddress)
            );
        }

        _ = NeuronResetNormalSampler.Address(
            sliceAddress.NeuronResetGeneration,
            randomMatrixOrdinal: 1UL,
            elementIndex: 0UL,
            samplerAttempt: 0U
        );
    }

    private static float[] Allocate(int modelWidth)
    {
        return modelWidth <= Array.MaxLength
            ? new float[modelWidth]
            : throw new ParameterRegistryException("Neuron-reset weight slice cannot be represented by this engine.");
    }
}
