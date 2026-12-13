using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using static Kamerton.Diagnostics.CompletedReset.CompletedResetValidationPrimitives;

namespace Kamerton.Diagnostics.CompletedReset;

internal static class CompletedResetMaterialAuthentication
{
    /// <summary>
    /// Replays the reset material independently and requires every replayed slice to bind its event slice and
    /// to carry the bytes whose digests the event records.
    /// </summary>
    internal static IReadOnlyList<CompletedResetMaterialSlice> Authenticate<TDescriptor>(
        string configurationSha256,
        string parameterGenerationId,
        CompletedResetEventSnapshot resetEvent,
        ICompletedResetMaterialReplay materialReplay,
        IReadOnlyList<TDescriptor> parameterPlan
    )
        where TDescriptor : IGraphParameterMetadata
    {
        CompletedResetMaterialReplayRequest replayRequest = new(
            configurationSha256,
            parameterGenerationId,
            resetEvent.ParameterSeed,
            resetEvent.InitializationIdentitySha256,
            resetEvent.SelectedSlices
        );
        IReadOnlyList<CompletedResetMaterialSlice> replayed = materialReplay.Replay(replayRequest)
            ?? throw Failure(
                CompletedResetValidationRule.MaterialReplay,
                "Reset-material replay returned a missing result."
            );
        if (replayed.Count != resetEvent.SelectedSlices.Count)
        {
            throw Failure(
                CompletedResetValidationRule.MaterialReplay,
                "Reset-material replay returned the wrong slice inventory."
            );
        }

        for (int index = 0; index < replayed.Count; index++)
        {
            CompletedResetEventSliceSnapshot expected = resetEvent.SelectedSlices[index];
            CompletedResetMaterialSlice actual = replayed[index]
                ?? throw Failure(
                    CompletedResetValidationRule.MaterialReplay,
                    "Reset-material replay returned an incomplete slice."
                );
            RequireSlice(expected, actual, parameterPlan);
        }

        return replayed;
    }

    /// <summary>Requires one replayed slice to bind its event slice, then checks each of its three payloads.</summary>
    private static void RequireSlice<TDescriptor>(
        CompletedResetEventSliceSnapshot expected,
        CompletedResetMaterialSlice actual,
        IReadOnlyList<TDescriptor> parameterPlan
    )
        where TDescriptor : IGraphParameterMetadata
    {
        if (
            actual.Selection != expected
            || !string.Equals(actual.UpProjectionEventSha256, expected.UpProjectionRowSha256, StringComparison.Ordinal)
            || !string.Equals(
                actual.GateProjectionEventSha256,
                expected.GateProjectionRowSha256,
                StringComparison.Ordinal
            )
            || !string.Equals(
                actual.DownProjectionEventSha256,
                expected.DownProjectionColumnSha256,
                StringComparison.Ordinal
            )
        )
        {
            throw Failure(
                CompletedResetValidationRule.MaterialReplay,
                "Reset-material replay does not bind the completed event."
            );
        }

        RequireSlicePayload(
            actual.UpProjectionRow,
            parameterPlan,
            GraphParameterRole.BlockUpProjectionWeight,
            expected.BlockNumber,
            expected.UpProjectionRowSha256,
            dimensionIndex: 1,
            "replayed up-projection row",
            CompletedResetValidationRule.MaterialReplay
        );
        RequireSlicePayload(
            actual.GateProjectionRow,
            parameterPlan,
            GraphParameterRole.BlockGateProjectionWeight,
            expected.BlockNumber,
            expected.GateProjectionRowSha256,
            dimensionIndex: 1,
            "replayed gate-projection row",
            CompletedResetValidationRule.MaterialReplay
        );
        RequireSlicePayload(
            actual.DownProjectionColumn,
            parameterPlan,
            GraphParameterRole.BlockDownProjectionWeight,
            expected.BlockNumber,
            expected.DownProjectionColumnSha256,
            dimensionIndex: 0,
            "replayed down-projection column",
            CompletedResetValidationRule.MaterialReplay
        );
    }

    private static void RequireSlicePayload<TDescriptor>(
        CompletedResetBinary32Payload payload,
        IReadOnlyList<TDescriptor> parameterPlan,
        GraphParameterRole role,
        int blockNumber,
        string expectedEventSha256,
        int dimensionIndex,
        string description,
        CompletedResetValidationRule rule
    )
        where TDescriptor : IGraphParameterMetadata
    {
        TDescriptor descriptor = parameterPlan[FindParameter(parameterPlan, role, blockNumber)];
        int expectedElementCount = checked((int)descriptor.Shape[dimensionIndex]);
        RequireBinary32Payload(payload, expectedElementCount, description, rule);
        string contentSha256 = HashResetSlice(descriptor.Name, payload.Bits);
        if (!string.Equals(contentSha256, expectedEventSha256, StringComparison.Ordinal))
        {
            throw Failure(rule, $"The {description} bytes do not match the completed event slice digest.");
        }
    }
}
