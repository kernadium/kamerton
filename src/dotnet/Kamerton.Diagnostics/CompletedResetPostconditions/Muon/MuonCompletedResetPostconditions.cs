using System;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using static Kamerton.Diagnostics.CompletedReset.CompletedResetValidationPrimitives;

namespace Kamerton.Diagnostics.CompletedResetPostconditions;

/// <summary>Exact zero image for selected Muon neurons and byte-exact untouched peers, independently checked.</summary>
internal static class MuonCompletedResetPostconditions
{
    internal static void Require(
        ParameterShapeDescriptor descriptor,
        ReadOnlySpan<bool> selected,
        CompletedResetMomentSnapshot before,
        CompletedResetMomentSnapshot after
    )
    {
        if (before.RepresentationId != after.RepresentationId)
        {
            throw Failure(
                CompletedResetValidationRule.SnapshotPayload,
                "Muon reset changed its momentum representation."
            );
        }
        if (before.RepresentationId == Binary32Representation)
        {
            RequireBinary32(selected, before, after);
            return;
        }
        MuonBlockLayout layout = new(descriptor);
        for (int neuron = 0; neuron < layout.NeuronCount; neuron++)
        {
            RequireNeuron(layout, neuron, selected, before, after);
        }
    }

    private static void RequireBinary32(
        ReadOnlySpan<bool> selected,
        CompletedResetMomentSnapshot before,
        CompletedResetMomentSnapshot after
    )
    {
        for (int element = 0; element < selected.Length; element++)
        {
            int expected = selected[element] ? 0 : before.Binary32!.Bits[element];
            if (after.Binary32!.Bits[element] != expected)
            {
                throw Failure(CompletedResetValidationRule.Binary32MomentImage, "Muon32 reset image differs.");
            }
        }
    }

    private static void RequireNeuron(
        MuonBlockLayout layout,
        int neuron,
        ReadOnlySpan<bool> selected,
        CompletedResetMomentSnapshot before,
        CompletedResetMomentSnapshot after
    )
    {
        bool reset = selected[layout.Element(neuron, 0)];
        for (int modelIndex = 0; modelIndex < layout.ModelWidth; modelIndex++)
        {
            int element = layout.Element(neuron, modelIndex);
            if (selected[element] != reset)
            {
                throw Failure(
                    CompletedResetValidationRule.Q8MomentImage,
                    "Muon reset selection is not a complete neuron."
                );
            }
            byte expected = reset ? (byte)127 : before.Codes!.Bytes[element];
            if (after.Codes!.Bytes[element] != expected)
            {
                throw Failure(
                    CompletedResetValidationRule.Q8MomentImage,
                    "Muon8 selected code or untouched peer differs."
                );
            }
        }
        for (int block = 0; block < layout.BlocksPerNeuron; block++)
        {
            int scale = layout.Scale(neuron, block);
            if (after.Scales!.Bits[scale] != (reset ? 0 : before.Scales!.Bits[scale]))
            {
                throw Failure(
                    CompletedResetValidationRule.Q8MomentImage,
                    "Muon8 selected scale or untouched peer differs."
                );
            }
        }
    }
}
