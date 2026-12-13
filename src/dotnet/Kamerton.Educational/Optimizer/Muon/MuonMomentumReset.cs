using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Resets;

namespace Kamerton.Educational.Optimizer.Muon;

/// <summary>Complete neuron reset; q8 peers are never decoded/re-encoded.</summary>
internal static class MuonMomentumReset
{
    internal static OptimizerParameterMomentState Apply(
        ParameterShapeDescriptor descriptor,
        OptimizerParameterMomentState current,
        NeuronResetSelectionIndex selection
    )
    {
        MuonBlockLayout layout = new(descriptor);
        if (current.FirstMoment is MuonMomentumStorage linear)
        {
            bool[] selected = new bool[layout.NeuronCount];
            for (int neuron = 0; neuron < selected.Length; neuron++)
            {
                selected[neuron] = selection.TryGetReplacement(descriptor, (ulong)layout.Element(neuron, 0), out _);
            }
            return new OptimizerParameterMomentState(
                descriptor.Name,
                MuonMomentumCodec.Reset(descriptor, linear, selected)
            );
        }
        float[] values = ((MuonBinary32MomentumStorage)current.FirstMoment).Values.ToArray();
        for (int element = 0; element < values.Length; element++)
        {
            if (selection.TryGetReplacement(descriptor, (ulong)element, out _))
            {
                values[element] = 0.0F;
            }
        }
        return new OptimizerParameterMomentState(
            descriptor.Name,
            MuonBinary32MomentumStorage.Create(descriptor, values)
        );
    }
}
