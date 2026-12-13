using System.Diagnostics.CodeAnalysis;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.Muon;
using Kamerton.Educational.Optimizer.Parameter;
using Kamerton.Educational.Optimizer.Q8;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Resets;

namespace Kamerton.Educational.Optimizer.Moments;

/// <summary>The closed pair of physical moment representations, with their own update and reset behavior.</summary>
internal closed class ParameterMoments
{
    internal abstract OptimizerParameterMomentState Update(ParameterUpdate update);

    internal abstract OptimizerParameterMomentState Reset(
        ParameterShapeDescriptor descriptor,
        NeuronResetSelectionIndex selection
    );

    internal static ParameterMoments From(
        OptimizerParameterMomentState state,
        string unknownStorageMessage = "Optimizer-state moment pair has incompatible storage representations."
    )
    {
        return (state.FirstMoment, state.SecondMoment) switch
        {
            (Binary32MomentStorage first, Binary32MomentStorage second) => new Binary32Moments(first, second),
            (BlockwiseQ8MomentStorage first, BlockwiseQ8MomentStorage second) => new BlockwiseQ8Moments(first, second),
            _ => throw new OptimizerException(unknownStorageMessage),
        };
    }

    /// <summary>One engine-owned logical decoder; callers keep their existing contextual refusal classes.</summary>
    internal static bool TryToBinary32(OptimizerMomentStorage storage, [NotNullWhen(true)] out float[]? values)
    {
        switch (storage)
        {
            case MuonMomentumStorage momentum:
                values = momentum.Decode();
                return true;
            case Binary32MomentStorage binary32:
                values = binary32.Values.ToArray();
                return true;
            case BlockwiseQ8MomentStorage q8:
                values = OptimizerQ8MomentTraversal.Decode<OptimizerQ8Binary32Arithmetic>(q8);
                return true;
            default:
                values = null;
                return false;
        }
    }
}
