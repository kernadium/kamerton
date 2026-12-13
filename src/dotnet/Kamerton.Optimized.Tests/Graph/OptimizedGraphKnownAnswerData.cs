using System;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Optimized.Tests.Graph;

/// <summary>One exact gradient tensor in canonical registry order.</summary>
internal sealed record OptimizedGraphExpectedGradient(string Name, float[] Values);

/// <summary>Pinned result of one independent two-row, two-block graph evaluation.</summary>
internal sealed record OptimizedGraphKnownAnswer(
    LossIdentity LossIdentity,
    bool OutputBias,
    float[] Output,
    float Loss,
    float[] InputGradient,
    OptimizedGraphExpectedGradient[] Gradients
);

/// <summary>Local exact-bit KAT data derived from an independent scalar fp32 evaluation.</summary>
internal static class OptimizedGraphKnownAnswerData
{
    internal static float[] Input => [0.7F, -1.1F, -0.4F, 0.9F];

    internal static float[] MeanSquaredErrorTarget => [0.2F, -0.5F, -0.3F, 0.4F];

    internal static uint[] ClassIndexTarget => [1U, 0U];

    internal static OptimizedGraphKnownAnswer MeanSquaredErrorBiasFree =>
        new(
            LossIdentity.MeanSquaredError,
            OutputBias: false,
            Bits(0x3F45E364U, 0xBF462766U, 0xBF30EBA9U, 0x3F49C19AU),
            Bit(0x3E34FECCU),
            Bits(0x3D5F51F8U, 0xBD5F1FC5U, 0xBD9B24C5U, 0x3DBB4A97U),
            OptimizedGraphExpectedGradients.MseBiasFreeGradients()
        );

    internal static OptimizedGraphKnownAnswer MeanSquaredErrorBiased =>
        new(
            LossIdentity.MeanSquaredError,
            OutputBias: true,
            Bits(0x3F6C49CAU, 0xBF795A99U, 0xBF0A8542U, 0x3F168E67U),
            Bit(0x3E5748E0U),
            Bits(0x3D7039B2U, 0xBDB7A529U, 0xBD35B92CU, 0x3D45F95EU),
            OptimizedGraphExpectedGradients.MseBiasedGradients()
        );

    internal static OptimizedGraphKnownAnswer CrossEntropyBiasFree =>
        new(
            LossIdentity.SoftmaxCrossEntropy,
            OutputBias: false,
            Bits(0x3F45E364U, 0xBF462766U, 0xBF30EBA9U, 0x3F49C19AU),
            Bit(0x3FDB2AB0U),
            Bits(0x3D35F642U, 0xBE182AC0U, 0xBE21D536U, 0x3E440466U),
            OptimizedGraphExpectedGradients.CrossEntropyBiasFreeGradients()
        );

    internal static OptimizedGraphKnownAnswer CrossEntropyBiased =>
        new(
            LossIdentity.SoftmaxCrossEntropy,
            OutputBias: true,
            Bits(0x3F6C49CAU, 0xBF795A99U, 0xBF0A8542U, 0x3F168E67U),
            Bit(0x3FDC8D8BU),
            Bits(0x3D3FE8A6U, 0xBE207C34U, 0xBE162839U, 0x3E35E009U),
            OptimizedGraphExpectedGradients.CrossEntropyBiasedGradients()
        );

    internal static float[] ParameterValues(ParameterShapeDescriptor descriptor)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        string parameterName = descriptor.Name.CanonicalName;
        return parameterName.StartsWith("blocks.", StringComparison.Ordinal)
            ? BlockParameterValues(parameterName)
            : BoundaryParameterValues(parameterName);
    }

    private static float[] BoundaryParameterValues(string parameterName)
    {
        return parameterName switch
        {
            "input_projection.weight" => [0.8F, -0.3F, 0.2F, 0.6F],
            "final_normalization.normalization_scale" => [1.05F, 0.85F],
            "output_projection.weight" => [0.6F, -0.25F, -0.35F, 0.75F],
            "output_projection.bias" => [0.15F, -0.2F],
            _ => throw new ArgumentException("Unexpected KAT parameter name.", nameof(parameterName)),
        };
    }

    private static float[] BlockParameterValues(string parameterName)
    {
        return parameterName switch
        {
            "blocks.00000000.normalization_scale" => [1.1F, 0.9F],
            "blocks.00000000.up_projection.weight" => [0.5F, -0.7F, -0.4F, 0.8F],
            "blocks.00000000.gate_projection.weight" => [0.3F, 0.6F, -0.9F, 0.2F],
            "blocks.00000000.down_projection.weight" => [0.7F, -0.2F, 0.4F, 0.5F],
            "blocks.00000001.normalization_scale" => [0.95F, 1.2F],
            "blocks.00000001.up_projection.weight" => [-0.6F, 0.4F, 0.7F, 0.3F],
            "blocks.00000001.gate_projection.weight" => [0.2F, -0.8F, 0.5F, 0.9F],
            "blocks.00000001.down_projection.weight" => [-0.3F, 0.65F, 0.55F, -0.45F],
            _ => throw new ArgumentException("Unexpected KAT parameter name.", nameof(parameterName)),
        };
    }

    internal static float Bit(uint bits)
    {
        return BitConverter.UInt32BitsToSingle(bits);
    }

    internal static float[] Bits(params uint[] bits)
    {
        float[] values = new float[bits.Length];
        for (int index = 0; index < values.Length; index++)
        {
            values[index] = Bit(bits[index]);
        }

        return values;
    }
}
