using System;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics.CompletedReset;
using static Kamerton.Diagnostics.CompletedReset.CompletedResetValidationPrimitives;

namespace Kamerton.Diagnostics.CompletedResetPostconditions;

/// <summary>Read-only Muon snapshot authentication; no optimizer producer implementation is imported.</summary>
internal static class MuonCompletedResetAuthentication
{
    internal static void RequireMomentum(
        ParameterShapeDescriptor descriptor,
        CompletedResetMomentSnapshot? source,
        bool quantized,
        string role
    )
    {
        CompletedResetMomentSnapshot moment = source
            ?? throw Failure(CompletedResetValidationRule.SnapshotPayload, "Muon momentum is missing.");
        int count = checked((int)descriptor.Shape.ElementCount);
        if (!quantized)
        {
            if (
                moment.RepresentationId != Binary32Representation
                || moment.Binary32 is null
                || moment.Codes is not null
                || moment.Scales is not null
            )
            {
                throw Failure(CompletedResetValidationRule.SnapshotPayload, "Muon32 momentum representation differs.");
            }
            RequireBinary32Payload(moment.Binary32, count, role, CompletedResetValidationRule.SnapshotPayload);
            CompletedResetSnapshotChecks.RequireFinite(
                moment.Binary32.Bits,
                requireNonnegative: false,
                role: "Muon momentum"
            );
            return;
        }
        MuonBlockLayout layout = new(descriptor);
        if (
            moment.RepresentationId != "muon_linear_q8"
            || moment.Binary32 is not null
            || moment.Codes is null
            || moment.Scales is null
        )
        {
            throw Failure(CompletedResetValidationRule.SnapshotPayload, "Muon8 momentum representation differs.");
        }
        RequireBytePayload(moment.Codes, count, role, CompletedResetValidationRule.SnapshotPayload);
        RequireBinary32Payload(moment.Scales, layout.ScaleCount, role, CompletedResetValidationRule.SnapshotPayload);
        RequireBlocks(layout, moment);
    }

    internal static void RequireProducts(ModelConfiguration model, CompletedResetCohortSnapshot cohorts)
    {
        for (int block = 0; block < model.BlockCount; block++)
        {
            for (int neuron = 0; neuron < model.IntermediateWidth; neuron++)
            {
                int ordinal = checked((int)IntermediateCohortOrdinal(model, block, neuron));
                if (
                    cohorts.FirstBetaProduct.Bits[ordinal] != 0x3f800000
                    || cohorts.SecondBetaProduct.Bits[ordinal] != 0x3f800000
                )
                {
                    throw Failure(
                        CompletedResetValidationRule.SnapshotFiniteDomain,
                        "Muon cohort products must be positive one."
                    );
                }
            }
        }
    }

    private static void RequireBlocks(MuonBlockLayout layout, CompletedResetMomentSnapshot moment)
    {
        for (int neuron = 0; neuron < layout.NeuronCount; neuron++)
        {
            for (int block = 0; block < layout.BlocksPerNeuron; block++)
            {
                RequireBlock(layout, moment, neuron, block);
            }
        }
    }

    private static void RequireBlock(MuonBlockLayout layout, CompletedResetMomentSnapshot moment, int neuron, int block)
    {
        int bits = moment.Scales!.Bits[layout.Scale(neuron, block)];
        float scale = BitConverter.Int32BitsToSingle(bits);
        if (bits < 0 || !float.IsFinite(scale))
        {
            throw Failure(CompletedResetValidationRule.SnapshotFiniteDomain, "Muon scale is invalid.");
        }
        bool endpoint = false;
        for (int within = 0; within < layout.BlockLength(block); within++)
        {
            byte code = moment.Codes!.Bytes[layout.Element(neuron, (block * MuonBlockLayout.BlockSize) + within)];
            if (code == 255 || (bits == 0 && code != 127))
            {
                throw Failure(
                    CompletedResetValidationRule.SnapshotPayload,
                    "Muon code is reserved or zero block differs."
                );
            }
            endpoint |= code is 0 or 254;
        }
        if (scale > 0.0F && !endpoint)
        {
            throw Failure(CompletedResetValidationRule.SnapshotPayload, "Muon block endpoint is absent.");
        }
    }
}
