using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.DataTypes;

namespace Kamerton.Educational.Optimizer.Muon;

/// <summary>
/// Exact quotient/product/integer linear encoder; frozen blocks are copied, never decoded back into state.
/// </summary>
internal static class MuonMomentumCodec
{
    internal static MuonMomentumStorage Encode(
        ParameterShapeDescriptor descriptor,
        ReadOnlySpan<float> values,
        ReadOnlySpan<bool> active,
        MuonMomentumStorage previous
    )
    {
        MuonBlockLayout layout = new(descriptor);
        previous.RequireDescriptor(descriptor);
        if ((ulong)values.Length != descriptor.Shape.ElementCount || active.Length != values.Length)
        {
            throw new OptimizerException("Muon encoder value or complete-cohort mask shape differs.");
        }
        byte[] codes = previous.Codes.ToArray();
        float[] scales = previous.Scales.ToArray();
        for (int neuron = 0; neuron < layout.NeuronCount; neuron++)
        {
            for (int block = 0; block < layout.BlocksPerNeuron; block++)
            {
                int start = checked(block * MuonBlockLayout.BlockSize);
                bool selected = active[layout.Element(neuron, 0)];
                float scale = 0.0F;
                for (int within = 0; within < layout.BlockLength(block); within++)
                {
                    int element = layout.Element(neuron, start + within);
                    DataTypeOperations.ValidateFinite(values[element], "Muon new momentum");
                    if (active[element] != selected)
                    {
                        throw new OptimizerException("Muon codec block cannot contain a partial cohort.");
                    }
                    scale = Math.Max(scale, Math.Abs(values[element]));
                }
                if (!selected)
                {
                    continue;
                }
                scales[layout.Scale(neuron, block)] = scale;
                for (int within = 0; within < layout.BlockLength(block); within++)
                {
                    int element = layout.Element(neuron, start + within);
                    codes[element] = EncodeValue(values[element], scale);
                }
            }
        }
        return MuonMomentumStorage.Create(descriptor, codes, scales);
    }

    internal static MuonMomentumStorage Reset(
        ParameterShapeDescriptor descriptor,
        MuonMomentumStorage previous,
        ReadOnlySpan<bool> selected
    )
    {
        MuonBlockLayout layout = new(descriptor);
        previous.RequireDescriptor(descriptor);
        if (selected.Length != layout.NeuronCount)
        {
            throw new OptimizerException("Muon reset neuron inventory differs.");
        }
        byte[] codes = previous.Codes.ToArray();
        float[] scales = previous.Scales.ToArray();
        for (int neuron = 0; neuron < layout.NeuronCount; neuron++)
        {
            if (!selected[neuron])
            {
                continue;
            }
            for (int modelIndex = 0; modelIndex < layout.ModelWidth; modelIndex++)
            {
                codes[layout.Element(neuron, modelIndex)] = 127;
            }
            for (int block = 0; block < layout.BlocksPerNeuron; block++)
            {
                scales[layout.Scale(neuron, block)] = 0.0F;
            }
        }
        return MuonMomentumStorage.Create(descriptor, codes, scales);
    }

    private static byte EncodeValue(float value, float scale)
    {
        if (scale == 0.0F || value == 0.0F)
        {
            return 127;
        }
        float normalized = Binary32Arithmetic.Divide(value, scale, "Muon normalized momentum");
        float scaled = Binary32Arithmetic.Multiply(127.0F, normalized, "Muon integer-grid momentum");
        float integer = MathF.Round(scaled, MidpointRounding.ToEven);
        if (normalized is < -1.0F or > 1.0F || integer is < -127.0F or > 127.0F)
        {
            throw new OptimizerException("Muon momentum is outside its linear codec domain.");
        }
        return checked((byte)(checked((int)integer) + 127));
    }
}
