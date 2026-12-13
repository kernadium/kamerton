using System;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.Step;

/// <summary>OPT-STATE-001 parameter-role rules derived from authenticated graph metadata.</summary>
internal readonly struct OptimizerParameterSemantics : IOptimizerMomentStoragePolicy<ParameterShapeDescriptor>
{
    internal const ulong BlockwiseQ8ElementThreshold = 4096;
    internal const ulong BlockwiseQ8BlockSize = OptimizerMomentShape.BlockSize;

    internal static bool UsesWeightDecay(ParameterShapeDescriptor descriptor)
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        return descriptor.GraphRole switch
        {
            GraphParameterRole.InputProjectionWeight
            or GraphParameterRole.BlockNormalizationScale
            or GraphParameterRole.BlockUpProjectionWeight
            or GraphParameterRole.BlockGateProjectionWeight
            or GraphParameterRole.BlockDownProjectionWeight
            or GraphParameterRole.FinalNormalizationScale
            or GraphParameterRole.OutputProjectionWeight => true,
            GraphParameterRole.OutputProjectionBias => false,
            _ => throw new OptimizerException("Parameter role is outside the closed GRAPH-001 registry."),
        };
    }

    public static OptimizerMomentStorageKind GetMomentStorageKind(
        OptimizerVariant optimizerVariant,
        ParameterShapeDescriptor descriptor
    )
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        if (OptimizerVariantContract.IsMuon(optimizerVariant))
        {
            return MuonBlockLayout.Owns(descriptor)
                ? OptimizerMomentStorageKind.EngineOwned
                : OptimizerMomentStorageKind.Binary32;
        }

        return optimizerVariant switch
        {
            OptimizerVariant.AdamW32 => OptimizerMomentStorageKind.Binary32,
            OptimizerVariant.HybridBlockwiseAdamW8Bit => descriptor.Kind == ParameterKind.MatrixWeight
            && descriptor.Shape.ElementCount >= BlockwiseQ8ElementThreshold
                ? OptimizerMomentStorageKind.BlockwiseQ8
                : OptimizerMomentStorageKind.Binary32,
            _ => throw new OptimizerException("Optimizer variant is outside the closed OPT-STATE-001 registry."),
        };
    }
}
