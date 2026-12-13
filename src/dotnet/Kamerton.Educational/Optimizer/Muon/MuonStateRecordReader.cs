using Kamerton.Contracts.V1.Configuration;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer.Muon;

/// <summary>Decodes one Muon-owned matrix; shared code owns traversal and the AdamW remainder.</summary>
internal static class MuonStateRecordReader
{
    internal static OptimizerParameterMomentState Read(
        OptimizerVariant variant,
        ParameterShapeDescriptor descriptor,
        OptimizerOwnedRecordLookup records
    )
    {
        string prefix = descriptor.Name.CanonicalName + ".muon_momentum";
        OptimizerMomentStorage momentum =
            variant == OptimizerVariant.MuonHybrid32
                ? MuonBinary32MomentumStorage.Create(descriptor, records.Binary32(prefix))
                : MuonMomentumStorage.Create(
                    descriptor,
                    records.Unsigned8(prefix + ".moment_code"),
                    records.Binary32(prefix + ".moment_scale")
                );
        return new OptimizerParameterMomentState(descriptor.Name, momentum);
    }
}
