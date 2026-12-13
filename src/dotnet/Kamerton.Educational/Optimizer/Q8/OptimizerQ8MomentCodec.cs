using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.Moments;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer.Q8;

/// <summary>Encodes and decodes the persisted OPT-STATE-001 q8 moment representation.</summary>
internal readonly struct OptimizerQ8MomentCodec : IOptimizerQ8BlockEncoder, IOptimizerQ8NearestCodeSearch
{
    /// <summary>Encodes one finite logical fp32 moment into tensor-local 256-element blocks.</summary>
    internal static BlockwiseQ8MomentStorage Encode(
        ParameterShapeDescriptor descriptor,
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> logicalMoment
    )
    {
        OptimizerQ8MomentTraversal.RequireLogicalMomentShape(descriptor, momentKind, logicalMoment);
        ValidateLogicalMoment(logicalMoment, momentKind);
        // The encoder type argument selects this engine's own arithmetic and search at compile time.
        return OptimizerQ8MomentTraversal.EncodeValidatedMoment<OptimizerQ8MomentCodec>(
            descriptor,
            momentKind,
            logicalMoment
        );
    }

    /// <summary>Reads one logical moment for inspection without materializing or changing its tensor.</summary>
    internal static OptimizerMomentValue InspectElement(BlockwiseQ8MomentStorage storage, int elementIndex)
    {
        ArgumentNullException.ThrowIfNull(storage);
        ArgumentOutOfRangeException.ThrowIfNegative(elementIndex);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(elementIndex, storage.Codes.Length);
        OptimizerQ8Codebooks.EnsureAuthenticated();
        int blockNumber = elementIndex / checked((int)OptimizerParameterSemantics.BlockwiseQ8BlockSize);
        // OPT-STATE-001: logical moment = scale[block] * codebook[code], using the existing FP32 decoder.
        // Inspection reads one value and never rewrites codes, scales or optimizer state.
        float value = OptimizerQ8Binary32Arithmetic.MultiplyRoundToEven(
            storage.Scales[blockNumber],
            OptimizerQ8MomentTraversal.Codebook(storage.MomentKind)[storage.Codes[elementIndex]]
        );
        return new QuantizedMomentValue(value, blockNumber, storage.Scales[blockNumber], storage.Codes[elementIndex]);
    }

    /// <summary>Encodes exactly one nonempty tensor-local block from bounded logical scratch.</summary>
    public static float EncodeBlock(
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> logicalMoment,
        Span<byte> destinationCodes
    )
    {
        OptimizerQ8MomentTraversal.RequireBlockShape(momentKind, logicalMoment, destinationCodes);
        ValidateLogicalMoment(logicalMoment, momentKind);
        uint scaleBits = MaximumMagnitudeBits(logicalMoment);
        // q = nearest_code(round_fp32(value / scale)); this engine owns both operations.
        return OptimizerQ8MomentTraversal.EncodeBlockFromScale<OptimizerQ8Binary32Arithmetic, OptimizerQ8MomentCodec>(
            scaleBits,
            momentKind,
            logicalMoment,
            destinationCodes
        );
    }

    /// <summary>Selects the nearest authenticated entry, preserving the engine's lower-code tie rule.</summary>
    public static byte FindNearestCode(float normalized, ReadOnlySpan<float> codebook)
    {
        double value = normalized;
        int nearestCode = 0;
        double nearestDistance = Math.Abs((double)codebook[0] - value);
        for (int momentCode = 1; momentCode < codebook.Length; momentCode++)
        {
            double distance = Math.Abs((double)codebook[momentCode] - value);
            if (distance < nearestDistance)
            {
                nearestCode = momentCode;
                nearestDistance = distance;
            }
        }

        return checked((byte)nearestCode);
    }

    private static uint MaximumMagnitudeBits(ReadOnlySpan<float> block)
    {
        uint maximum = 0U;
        foreach (float value in block)
        {
            maximum = Math.Max(
                maximum,
                BitConverter.SingleToUInt32Bits(value) & OptimizerQ8Binary32Arithmetic.MagnitudeMask
            );
        }

        return maximum;
    }

    private static void ValidateLogicalMoment(ReadOnlySpan<float> logicalMoment, OptimizerMomentKind momentKind)
    {
        foreach (float value in logicalMoment)
        {
            uint bits = BitConverter.SingleToUInt32Bits(value);
            if (!float.IsFinite(value))
            {
                throw new OptimizerException("Logical q8 moment contains a nonfinite value.");
            }

            if (
                momentKind == OptimizerMomentKind.Second
                && (bits & OptimizerQ8Binary32Arithmetic.SignBit) != 0U
                && (bits & OptimizerQ8Binary32Arithmetic.MagnitudeMask) != 0U
            )
            {
                throw new OptimizerException("Second-moment entries must be nonnegative.");
            }
        }
    }
}
