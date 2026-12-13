using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics.CompletedReset;
using static Kamerton.Optimized.Tests.CompletedReset.CompletedResetMutationPrimitives;
using static Kamerton.TestSupport.CompletedReset.CompletedResetTestMutations;

namespace Kamerton.Optimized.Tests.CompletedReset;

internal sealed record CompletedResetMaterialForgery(
    CompletedResetValidationRequest Request,
    int[] PostParameterBits,
    string PostParameterSha256,
    int[] PostSliceBits,
    int[] ReplaySliceBits,
    string ReplaySliceSha256,
    string EchoedEventSliceSha256,
    string ForgedEventSliceSha256
);

internal static class CompletedResetMaterialForgeryTestData
{
    internal static CompletedResetMaterialForgery Create(CompletedResetValidationRequest valid)
    {
        CompletedResetStateSnapshot after = valid.After.CaptureAuthenticated();
        CompletedResetEventSnapshot resetEvent = after.LastResetEvent!;
        CompletedResetEventSliceSnapshot selection = resetEvent.SelectedSlices[0];
        ParameterShapePlan plan = ParameterShapePlan.Create(valid.Configuration.ModelConfiguration);
        int parameterIndex = FindParameter(plan, GraphParameterRole.BlockUpProjectionWeight, selection.BlockNumber);
        ParameterShapeDescriptor descriptor = plan[parameterIndex];
        CompletedResetParameterSnapshot parameter = after.Parameters[parameterIndex];
        int width = checked((int)descriptor.Shape[1]);
        int rowStart = checked(selection.IntermediateIndex * width);
        int[] forgedRow = Slice(parameter.Parameter.Bits, rowStart, width);
        forgedRow[0] ^= 1;
        int[] forgedParameterBits = Copy(parameter.Parameter.Bits);
        forgedRow.CopyTo(forgedParameterBits, rowStart);
        CompletedResetParameterSnapshot forgedParameter = new(
            parameter.CanonicalName,
            Copy(parameter.Dimensions),
            Binary32(forgedParameterBits),
            parameter.FirstMoment,
            parameter.SecondMoment
        );
        CompletedResetStateSnapshot forgedAfter = ReplaceParameter(after, parameterIndex, forgedParameter);
        ForgedCompletedResetMaterialReplay replay = new(valid.MaterialReplay, forgedRow);
        CompletedResetMaterialSlice replayed = Replay(valid, resetEvent, replay);
        CompletedResetValidationRequest forged = valid with
        {
            After = new FixedCompletedResetSnapshotSource(forgedAfter),
            MaterialReplay = replay,
        };
        return new CompletedResetMaterialForgery(
            forged,
            forgedParameterBits,
            forgedParameter.Parameter.Sha256,
            forgedRow,
            Copy(replayed.UpProjectionRow.Bits),
            replayed.UpProjectionRow.Sha256,
            replayed.UpProjectionEventSha256,
            CompletedResetValidationPrimitives.HashResetSlice(descriptor.Name, forgedRow)
        );
    }

    private static CompletedResetMaterialSlice Replay(
        CompletedResetValidationRequest valid,
        CompletedResetEventSnapshot resetEvent,
        ForgedCompletedResetMaterialReplay replay
    )
    {
        CompletedResetStateSnapshot before = valid.Before.CaptureAuthenticated();
        IReadOnlyList<CompletedResetMaterialSlice> replayed = replay.Replay(
            new CompletedResetMaterialReplayRequest(
                valid.Configuration.ConfigurationSha256,
                before.ParameterGenerationId,
                resetEvent.ParameterSeed,
                resetEvent.InitializationIdentitySha256,
                resetEvent.SelectedSlices
            )
        );
        return replayed.Count == 1
            ? replayed[0]
            : throw new InvalidOperationException("Completed-reset forgery fixture expected one replayed slice.");
    }

    private static int[] Slice(IReadOnlyList<int> source, int start, int count)
    {
        int[] result = new int[count];
        for (int index = 0; index < result.Length; index++)
        {
            result[index] = source[start + index];
        }

        return result;
    }
}
