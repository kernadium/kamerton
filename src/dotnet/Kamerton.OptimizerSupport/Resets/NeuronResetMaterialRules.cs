using System;
using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport.Reset;

namespace Kamerton.OptimizerSupport.Resets;

/// <summary>
/// Educational reset-material rules that the shared NeuronResetMaterialAuthentication calls
/// between its common checks: the walk over a request's selections, and the decoding of each
/// slice's three tensors against its block's weight descriptors, looked up in the plan per slice.
/// </summary>
internal sealed class ResetMaterialRules<TCohortLayout> : INeuronResetEngineMaterial<ParameterShapePlan, TCohortLayout>
    where TCohortLayout : class, IOptimizerEngineCohortLayout<ParameterShapePlan, TCohortLayout>
{
    public static void AuthenticateSelections(TCohortLayout layout, IReadOnlyList<NeuronResetSelection> selections)
    {
        NeuronResetSelection? prior = null;
        foreach (NeuronResetSelection selection in selections)
        {
            ulong expectedOrdinal;
            try
            {
                expectedOrdinal = layout.GetIntermediateCohortOrdinal(
                    selection.BlockNumber,
                    checked((ulong)selection.IntermediateIndex)
                );
            }
            catch (Exception error) when (error is ArgumentOutOfRangeException or OverflowException)
            {
                throw new OptimizerException("Reset selection coordinate is outside the parameter plan.", error);
            }

            if (selection.UpdateCohortOrdinal != expectedOrdinal)
            {
                throw new OptimizerException("Reset selection cohort ordinal is not derived from its coordinate.");
            }

            NeuronResetGenerationLedgerContract.RequireGeneration(selection.ResetGeneration);
            if (
                prior is not null
                && (
                    selection.BlockNumber < prior.BlockNumber
                    || (
                        selection.BlockNumber == prior.BlockNumber
                        && selection.IntermediateIndex <= prior.IntermediateIndex
                    )
                )
            )
            {
                throw new OptimizerException("Reset selections must be numerically sorted and unique.");
            }

            prior = selection;
        }
    }

    public static INeuronResetSliceDecoder CreateSliceDecoder(ParameterShapePlan parameterPlan)
    {
        return new PlanSliceDecoder(parameterPlan);
    }

    private static BlockWeightTriple GetWeightTriple(ParameterShapePlan parameterPlan, int blockNumber)
    {
        int blockStart;
        try
        {
            blockStart = checked(1 + (ParameterShapePlan.DescriptorsPerBlock * blockNumber));
        }
        catch (OverflowException error)
        {
            throw new OptimizerException("Reset selection block descriptor index overflows int32.", error);
        }

        try
        {
            ParameterShapeDescriptor up = parameterPlan[blockStart + 1];
            ParameterShapeDescriptor gate = parameterPlan[blockStart + 2];
            ParameterShapeDescriptor down = parameterPlan[blockStart + 3];
            if (
                !(
                    up.BlockOrdinal == blockNumber
                    && gate.BlockOrdinal == blockNumber
                    && down.BlockOrdinal == blockNumber
                    && up.GraphRole == GraphParameterRole.BlockUpProjectionWeight
                    && gate.GraphRole == GraphParameterRole.BlockGateProjectionWeight
                    && down.GraphRole == GraphParameterRole.BlockDownProjectionWeight
                )
            )
            {
                throw MissingWeightTriple();
            }

            return new BlockWeightTriple(up, gate, down);
        }
        catch (ArgumentOutOfRangeException error)
        {
            throw new OptimizerException("Reset selection block is outside the parameter plan.", error);
        }
    }

    private static float[] DecodeTensor(
        NeuronResetTensorMaterial material,
        ParameterShapeDescriptor expectedDescriptor,
        NeuronResetTensorAxis expectedAxis,
        int expectedFixedIndex,
        ulong expectedExtent
    )
    {
        if (!string.Equals(material.ParameterName, expectedDescriptor.Name.CanonicalName, StringComparison.Ordinal))
        {
            throw new OptimizerException("Reset tensor parameter name mismatch.");
        }

        if (material.Axis != expectedAxis || material.FixedIndex != expectedFixedIndex)
        {
            throw new OptimizerException("Reset tensor fixed axis or index mismatch.");
        }

        if (!(material.Extent == expectedExtent && material.ElementCount == expectedExtent))
        {
            throw new OptimizerException("Reset tensor extent or element count mismatch.");
        }

        return NeuronResetBinary32SourceAuthentication.DecodeStable(
            material.PayloadSource,
            expectedExtent,
            material.PayloadSha256
        );
    }

    private static OptimizerException MissingWeightTriple()
    {
        return new OptimizerException("Parameter plan lacks one unique neuron-reset weight triple.");
    }

    private sealed record BlockWeightTriple(
        ParameterShapeDescriptor Up,
        ParameterShapeDescriptor Gate,
        ParameterShapeDescriptor Down
    );

    /// <summary>Decodes each slice against its block's weight triple, looked up in the plan.</summary>
    private sealed class PlanSliceDecoder(ParameterShapePlan parameterPlan) : INeuronResetSliceDecoder
    {
        public DecodedNeuronResetTensors Decode(NeuronResetSelection selection, NeuronResetSliceMaterial material)
        {
            BlockWeightTriple weights = GetWeightTriple(parameterPlan, selection.BlockNumber);
            return new DecodedNeuronResetTensors(
                DecodeTensor(
                    material.UpProjectionRow,
                    weights.Up,
                    NeuronResetTensorAxis.Row,
                    selection.IntermediateIndex,
                    weights.Up.Shape[1]
                ),
                DecodeTensor(
                    material.GateProjectionRow,
                    weights.Gate,
                    NeuronResetTensorAxis.Row,
                    selection.IntermediateIndex,
                    weights.Gate.Shape[1]
                ),
                DecodeTensor(
                    material.DownProjectionColumn,
                    weights.Down,
                    NeuronResetTensorAxis.Column,
                    selection.IntermediateIndex,
                    weights.Down.Shape[0]
                )
            );
        }
    }
}
