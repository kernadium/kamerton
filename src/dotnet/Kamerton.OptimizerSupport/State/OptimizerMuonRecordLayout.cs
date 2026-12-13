using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.State;

/// <summary>Canonical Muon optimizer-state TensorPack record descriptors derived from graph metadata.</summary>
internal static class OptimizerMuonRecordLayout
{
    internal static OptimizerStateRecordDescriptor[] CreateOwnedParameterEntries(
        OptimizerVariant variant,
        ParameterShapeDescriptor descriptor,
        int parameterIndex
    )
    {
        string prefix = descriptor.Name.CanonicalName + ".muon_momentum";
        MuonBlockLayout layout = new(descriptor);
        if (variant == OptimizerVariant.MuonHybrid32)
        {
            return
            [
                new(
                    prefix,
                    ElementDType.Binary32,
                    descriptor.Shape,
                    OptimizerStateRecordRole.Binary32MuonMomentum,
                    parameterIndex
                ),
            ];
        }

        if (variant != OptimizerVariant.MuonHybridBlockwise8Bit)
        {
            throw OptimizerOwnedState.NotClaimed();
        }

        return
        [
            new(
                prefix + ".moment_code",
                ElementDType.Unsigned8,
                descriptor.Shape,
                OptimizerStateRecordRole.MuonMomentumCode,
                parameterIndex
            ),
            new(
                prefix + ".moment_scale",
                ElementDType.Binary32,
                layout.ScaleShape,
                OptimizerStateRecordRole.MuonMomentumScale,
                parameterIndex
            ),
        ];
    }
}
