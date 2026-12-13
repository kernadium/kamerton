using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Diagnostics.CompletedReset;
using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.OptimizerSupport;

namespace Kamerton.Optimized.Tests.CompletedReset;

/// <summary>Fixed immutable PRE or POST snapshot source for completed-reset validation.</summary>
internal sealed class FixedCompletedResetSnapshotSource(CompletedResetStateSnapshot snapshot)
    : IReadOnlyCompletedResetSnapshotSource
{
    public CompletedResetStateSnapshot CaptureAuthenticated()
    {
        return snapshot;
    }
}

/// <summary>Replays the exact authenticated material that produced one real reset candidate.</summary>
internal sealed class CapturedCompletedResetMaterialReplay(NeuronResetMaterialResult material)
    : ICompletedResetMaterialReplay
{
    public IReadOnlyList<CompletedResetMaterialSlice> Replay(CompletedResetMaterialReplayRequest request)
    {
        if (
            !string.Equals(request.ConfigurationSha256, material.Request.ConfigurationSha256, StringComparison.Ordinal)
            || !string.Equals(
                request.CurrentParameterGenerationId,
                material.Request.CurrentParameterGenerationId.Value,
                StringComparison.Ordinal
            )
            || request.SelectedSlices.Count != material.Slices.Count
        )
        {
            throw new InvalidOperationException(
                "Completed-reset replay request differs from captured material authority."
            );
        }

        CompletedResetMaterialSlice[] slices = new CompletedResetMaterialSlice[material.Slices.Count];
        for (int index = 0; index < slices.Length; index++)
        {
            NeuronResetSliceMaterial source = material.Slices[index];
            CompletedResetEventSliceSnapshot selection = request.SelectedSlices[index];
            slices[index] = new CompletedResetMaterialSlice(
                selection,
                Payload(source.UpProjectionRow),
                Payload(source.GateProjectionRow),
                Payload(source.DownProjectionColumn),
                selection.UpProjectionRowSha256,
                selection.GateProjectionRowSha256,
                selection.DownProjectionColumnSha256
            );
        }

        return slices;
    }

    private static CompletedResetBinary32Payload Payload(NeuronResetTensorMaterial source)
    {
        ReadOnlySpan<byte> bytes = source.LittleEndianBinary32Payload;
        int[] bits = new int[checked(bytes.Length / sizeof(int))];
        for (int index = 0; index < bits.Length; index++)
        {
            bits[index] = BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(index * sizeof(int), sizeof(int)));
        }

        return CompletedResetSnapshotTestAdapter.Binary32(bits);
    }
}

/// <summary>
/// Adversarial replay whose payload is self-consistent but whose event digest remains an echo.
/// </summary>
internal sealed class ForgedCompletedResetMaterialReplay(
    ICompletedResetMaterialReplay inner,
    IReadOnlyList<int> forgedUpProjectionBits
) : ICompletedResetMaterialReplay
{
    public IReadOnlyList<CompletedResetMaterialSlice> Replay(CompletedResetMaterialReplayRequest request)
    {
        IReadOnlyList<CompletedResetMaterialSlice> replayed = inner.Replay(request);
        CompletedResetMaterialSlice[] forged = new CompletedResetMaterialSlice[replayed.Count];
        for (int index = 0; index < forged.Length; index++)
        {
            forged[index] = replayed[index];
        }

        CompletedResetMaterialSlice source = forged[0];
        forged[0] = source with
        {
            UpProjectionRow = CompletedResetSnapshotTestAdapter.Binary32(forgedUpProjectionBits),
        };
        return forged;
    }
}

/// <summary>Replays q8 reset semantics from the admitted PRE moment representation.</summary>
internal sealed class CompletedResetQ8Replay : ICompletedResetQ8Replay
{
    public CompletedResetMomentSnapshot Replay(CompletedResetQ8ReplayRequest request)
    {
        OptimizerMomentKind momentKind = request.MomentKind switch
        {
            CompletedResetMomentKind.First => OptimizerMomentKind.First,
            CompletedResetMomentKind.Second => OptimizerMomentKind.Second,
            _ => throw new InvalidOperationException("Completed-reset q8 replay received an unknown moment kind."),
        };
        BlockwiseQ8MomentStorage before = BlockwiseQ8MomentStorage.CreateAuthenticated(
            request.Parameter,
            momentKind,
            Capture(request.Before.Codes!.Bytes),
            Floats(request.Before.Scales!.Bits)
        );
        float[] logical = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(before);
        for (int elementIndex = 0; elementIndex < request.SelectedElements.Count; elementIndex++)
        {
            if (request.SelectedElements[elementIndex])
            {
                logical[elementIndex] = 0.0F;
            }
        }

        return CompletedResetSnapshotTestAdapter.Moment(
            OptimizerQ8MomentCodec.Encode(request.Parameter, momentKind, logical)
        );
    }

    private static byte[] Capture(IReadOnlyList<byte> source)
    {
        byte[] values = new byte[source.Count];
        for (int index = 0; index < values.Length; index++)
        {
            values[index] = source[index];
        }

        return values;
    }

    private static float[] Floats(IReadOnlyList<int> source)
    {
        float[] values = new float[source.Count];
        for (int index = 0; index < values.Length; index++)
        {
            values[index] = BitConverter.Int32BitsToSingle(source[index]);
        }

        return values;
    }
}
