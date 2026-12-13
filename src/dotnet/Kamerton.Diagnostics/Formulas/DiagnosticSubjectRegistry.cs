using System;
using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics.Formulas;

/// <summary>Builds the ordered diagnostic subject roster and weight-block slices for one model configuration.</summary>
internal static class DiagnosticSubjectRegistry
{
    internal static IReadOnlyList<DiagnosticSubjectId> Create(
        ModelConfiguration configuration,
        out ParameterShapePlan parameterPlan
    )
    {
        ArgumentNullException.ThrowIfNull(configuration);
        parameterPlan = ParameterShapePlan.Create(configuration);
        int expectedCount = DiagnosticSubjectLayout.RequireSubjectCount(configuration, parameterPlan, WeightBlockCount);
        DiagnosticSubjectId[] subjects = new DiagnosticSubjectId[expectedCount];
        int nextIndex = AddNeurons(configuration, subjects, startIndex: 0);
        nextIndex = AddWeightBlocks(parameterPlan, subjects, nextIndex);
        nextIndex = AddLayers(configuration, subjects, nextIndex);
        if (nextIndex != subjects.Length)
        {
            throw new DiagnosticException("Diagnostic subject roster did not fill its authenticated extent.");
        }

        return Array.AsReadOnly(subjects);
    }

    internal static WeightBlockRange GetWeightBlockRange(ParameterShapeDescriptor descriptor, int blockOrdinal)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        int elementCount = checked((int)descriptor.Shape.ElementCount);
        if (blockOrdinal < 0)
        {
            throw new DiagnosticException("Diagnostic weight-block ordinal is out of range.");
        }

        return DiagnosticSubjectLayout.GetWeightBlockRange(
            elementCount,
            descriptor.Kind == ParameterKind.MatrixWeight,
            (uint)blockOrdinal
        );
    }

    private static int WeightBlockCount(ParameterShapeDescriptor descriptor) =>
        DiagnosticSubjectLayout.CountWeightBlocks(
            descriptor.Shape.ElementCount,
            descriptor.Kind == ParameterKind.MatrixWeight
        );

    private static int AddNeurons(ModelConfiguration configuration, DiagnosticSubjectId[] subjects, int startIndex)
    {
        int nextIndex = startIndex;
        for (int blockNumber = 0; blockNumber < configuration.BlockCount; blockNumber++)
        {
            for (int neuronIndex = 0; neuronIndex < configuration.IntermediateWidth; neuronIndex++)
            {
                subjects[nextIndex++] = new DiagnosticSubjectId(DiagnosticLevel.PerNeuron, blockNumber, neuronIndex);
            }
        }

        return nextIndex;
    }

    private static int AddWeightBlocks(ParameterShapePlan parameterPlan, DiagnosticSubjectId[] subjects, int startIndex)
    {
        int nextIndex = startIndex;
        for (int parameterIndex = 0; parameterIndex < parameterPlan.Count; parameterIndex++)
        {
            int blockCount = WeightBlockCount(parameterPlan[parameterIndex]);
            for (int blockOrdinal = 0; blockOrdinal < blockCount; blockOrdinal++)
            {
                subjects[nextIndex++] = new DiagnosticSubjectId(
                    DiagnosticLevel.PerWeightBlock,
                    parameterIndex,
                    blockOrdinal
                );
            }
        }

        return nextIndex;
    }

    private static int AddLayers(ModelConfiguration configuration, DiagnosticSubjectId[] subjects, int startIndex)
    {
        int nextIndex = startIndex;
        for (int layerOrdinal = 0; layerOrdinal < configuration.BlockCount + 1; layerOrdinal++)
        {
            subjects[nextIndex++] = new DiagnosticSubjectId(
                DiagnosticLevel.PerLayer,
                layerOrdinal,
                memberOrdinal: null
            );
        }

        return nextIndex;
    }
}
