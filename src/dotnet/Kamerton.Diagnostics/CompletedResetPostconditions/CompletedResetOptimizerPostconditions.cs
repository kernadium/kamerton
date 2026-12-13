using System;
using System.Collections.Generic;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics.CompletedReset;
using static Kamerton.Diagnostics.CompletedReset.CompletedResetValidationPrimitives;
using static Kamerton.Diagnostics.CompletedResetPostconditions.CompletedResetParameterRules;

namespace Kamerton.Diagnostics.CompletedResetPostconditions;

internal static class CompletedResetOptimizerPostconditions
{
    internal static void Require(CompletedResetValidationContext context, ParameterShapePlan parameterPlan)
    {
        for (int parameterIndex = 0; parameterIndex < parameterPlan.Count; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = parameterPlan[parameterIndex];
            bool[] selected = SelectedElements(descriptor, context.ResetEvent.SelectedSlices);
            CompletedResetParameterSnapshot before = context.Before.Parameters[parameterIndex];
            CompletedResetParameterSnapshot after = context.After.Parameters[parameterIndex];
            if (before.MuonMomentum is not null)
            {
                MuonCompletedResetPostconditions.Require(
                    descriptor,
                    selected,
                    before.MuonMomentum,
                    after.MuonMomentum
                        ?? throw Failure(
                            CompletedResetValidationRule.SnapshotPayload,
                            "Missing post-reset Muon momentum."
                        )
                );
                continue;
            }
            RequireMoment(
                context,
                descriptor,
                selected,
                before.FirstMoment,
                after.FirstMoment,
                CompletedResetMomentKind.First
            );
            RequireMoment(
                context,
                descriptor,
                selected,
                before.SecondMoment,
                after.SecondMoment,
                CompletedResetMomentKind.Second
            );
        }
    }

    private static void RequireMoment(
        CompletedResetValidationContext context,
        ParameterShapeDescriptor descriptor,
        bool[] selected,
        CompletedResetMomentSnapshot before,
        CompletedResetMomentSnapshot after,
        CompletedResetMomentKind momentKind
    )
    {
        if (string.Equals(before.RepresentationId, Binary32Representation, StringComparison.Ordinal))
        {
            RequireBinary32Moment(selected, before, after);
            return;
        }

        RequireQ8Moment(context, descriptor, selected, before, after, momentKind);
    }

    private static void RequireBinary32Moment(
        bool[] selected,
        CompletedResetMomentSnapshot before,
        CompletedResetMomentSnapshot after
    )
    {
        IReadOnlyList<int> beforeBits = before.Binary32!.Bits;
        IReadOnlyList<int> afterBits = after.Binary32!.Bits;
        for (int index = 0; index < selected.Length; index++)
        {
            int expected = selected[index] ? 0 : beforeBits[index];
            if (afterBits[index] != expected)
            {
                throw Failure(
                    CompletedResetValidationRule.Binary32MomentImage,
                    "Binary32 optimizer moments do not match the exact reset image."
                );
            }
        }
    }

    private static void RequireQ8Moment(
        CompletedResetValidationContext context,
        ParameterShapeDescriptor descriptor,
        bool[] selected,
        CompletedResetMomentSnapshot before,
        CompletedResetMomentSnapshot after,
        CompletedResetMomentKind momentKind
    )
    {
        CompletedResetMomentSnapshot replayed = context.Q8Replay.Replay(
            new CompletedResetQ8ReplayRequest(descriptor, momentKind, before, selected)
        )
            ?? throw Failure(
                CompletedResetValidationRule.Q8MomentReplay,
                "Q8 optimizer replay returned no expected image."
            );
        int elementCount = checked((int)descriptor.Shape.ElementCount);
        int scaleCount = checked(
            (int)(
                (descriptor.Shape.ElementCount / BlockwiseQ8BlockSize)
                + (descriptor.Shape.ElementCount % BlockwiseQ8BlockSize == 0 ? 0UL : 1UL)
            )
        );
        if (
            !string.Equals(replayed.RepresentationId, BlockwiseQ8Representation, StringComparison.Ordinal)
            || replayed.Binary32 is not null
            || replayed.Codes is null
            || replayed.Scales is null
        )
        {
            throw Failure(
                CompletedResetValidationRule.Q8MomentReplay,
                "Q8 optimizer replay returned the wrong representation."
            );
        }

        RequireBytePayload(
            replayed.Codes,
            elementCount,
            "replayed q8 code",
            CompletedResetValidationRule.Q8MomentReplay
        );
        RequireBinary32Payload(
            replayed.Scales,
            scaleCount,
            "replayed q8 scale",
            CompletedResetValidationRule.Q8MomentReplay
        );
        if (replayed != after)
        {
            throw Failure(
                CompletedResetValidationRule.Q8MomentImage,
                "Q8 optimizer codes and scales do not match the exact touched-block reset image."
            );
        }
    }
}
