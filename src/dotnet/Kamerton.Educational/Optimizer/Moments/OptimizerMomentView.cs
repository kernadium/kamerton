using System;
using System.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.Muon;
using Kamerton.Educational.Optimizer.Q8;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer.Moments;

/// <summary>A read-only logical slice of retained moments, including the physical q8 block metadata.</summary>
internal readonly struct OptimizerMomentView(OptimizerMomentStorage storage, int offset, int stride, int count)
{
    private readonly OptimizerMomentStorage storage = storage;
    private readonly int offset = offset;
    private readonly int stride = stride;
    internal int Count { get; } = count;

    internal OptimizerMomentValue this[int index]
    {
        get
        {
            ArgumentOutOfRangeException.ThrowIfNegative(index);
            ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, Count);
            int elementIndex = checked(offset + checked(index * stride));
            if (storage is Binary32MomentStorage binary32)
            {
                return new Binary32MomentValue(binary32.Values[elementIndex]);
            }

            if (storage is BlockwiseQ8MomentStorage quantized)
            {
                return OptimizerQ8MomentCodec.InspectElement(quantized, elementIndex);
            }
            if (storage is MuonMomentumStorage momentum)
            {
                (float value, int block, float scale, byte code) = momentum.Inspect(elementIndex);
                return new QuantizedMomentValue(value, block, scale, code);
            }
            throw new OptimizerException("Moment storage is outside the closed OPT-STATE-001 registry.");
        }
    }
}

/// <summary>
/// Physical inspection metadata exists exactly for quantized values, not as partly valid nullable fields.
/// </summary>
internal closed record OptimizerMomentValue(float Value);

internal sealed record Binary32MomentValue(float Value) : OptimizerMomentValue(Value);

[DebuggerDisplay("{Value} (block {BlockNumber}, scale {Scale}, code {Code})")]
internal sealed record QuantizedMomentValue(float Value, int BlockNumber, float Scale, byte Code)
    : OptimizerMomentValue(Value);

internal readonly record struct AdamMomentViews(OptimizerMomentView First, OptimizerMomentView Second);
