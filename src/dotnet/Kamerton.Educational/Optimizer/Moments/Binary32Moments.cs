using Kamerton.Educational.Optimizer.Parameter;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Resets;

namespace Kamerton.Educational.Optimizer.Moments;

/// <summary>Immutable FP32 moments between steps; updates and resets always create a fresh pair.</summary>
internal sealed class Binary32Moments(Binary32MomentStorage first, Binary32MomentStorage second) : ParameterMoments
{
    private readonly Binary32MomentStorage first = first;
    private readonly Binary32MomentStorage second = second;

    internal override OptimizerParameterMomentState Update(ParameterUpdate update)
    {
        return OptimizerBinary32ParameterTransition.ApplyBinary32(update, first, second);
    }

    internal override OptimizerParameterMomentState Reset(
        ParameterShapeDescriptor descriptor,
        NeuronResetSelectionIndex selection
    )
    {
        return new OptimizerParameterMomentState(
            descriptor.Name,
            ResetMoment(descriptor, first, OptimizerMomentKind.First, selection),
            ResetMoment(descriptor, second, OptimizerMomentKind.Second, selection)
        );
    }

    private static Binary32MomentStorage ResetMoment(
        ParameterShapeDescriptor descriptor,
        Binary32MomentStorage current,
        OptimizerMomentKind momentKind,
        NeuronResetSelectionIndex selection
    )
    {
        float[] values = current.Values.ToArray();
        for (int elementIndex = 0; elementIndex < values.Length; elementIndex++)
        {
            if (selection.TryGetReplacement(descriptor, (ulong)elementIndex, out _))
            {
                values[elementIndex] = 0.0F;
            }
        }
        return Binary32MomentStorage.CreateOwnedCandidate(descriptor.Shape, momentKind, values);
    }
}
