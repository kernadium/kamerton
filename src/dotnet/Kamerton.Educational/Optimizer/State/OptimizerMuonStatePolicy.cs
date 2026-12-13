using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.Muon;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.State;

namespace Kamerton.Educational.Optimizer.State;

/// <summary>The educational engine owns Muon state representation and codecs.</summary>
internal readonly partial struct OptimizerStatePolicy
{
    public static OptimizerStateRecordDescriptor[] CreateOwnedParameterEntries(
        OptimizerVariant variant,
        ParameterShapeDescriptor descriptor,
        int parameterIndex
    )
    {
        return OptimizerMuonRecordLayout.CreateOwnedParameterEntries(variant, descriptor, parameterIndex);
    }

    public static OptimizerStateRecordValues SelectOwnedRecordValues(
        OptimizerStateRecordDescriptor record,
        OptimizerParameterMomentState state
    )
    {
        return record.Role switch
        {
            OptimizerStateRecordRole.Binary32MuonMomentum
                when state.FirstMoment is MuonBinary32MomentumStorage binary => OptimizerStateRecordValues.Binary32(
                binary.Values
            ),
            OptimizerStateRecordRole.MuonMomentumCode when state.FirstMoment is MuonMomentumStorage linear =>
                OptimizerStateRecordValues.Unsigned8(linear.Codes),
            OptimizerStateRecordRole.MuonMomentumScale when state.FirstMoment is MuonMomentumStorage linear =>
                OptimizerStateRecordValues.Binary32(linear.Scales),
            _ => throw new OptimizerException("Muon record role and stored representation differ."),
        };
    }

    public static OptimizerParameterMomentState DecodeOwnedParameterState(
        OptimizerVariant variant,
        ParameterShapeDescriptor descriptor,
        OptimizerOwnedRecordLookup records
    )
    {
        return MuonStateRecordReader.Read(variant, descriptor, records);
    }

    public static void RequireOwnedParameterState(
        OptimizerVariant variant,
        ParameterShapeDescriptor descriptor,
        OptimizerParameterMomentState state
    )
    {
        MuonStateStorage.RequireEntry(variant, descriptor, state);
    }

    public static OptimizerParameterMomentState CaptureOwnedParameterState(
        ParameterShapeDescriptor descriptor,
        OptimizerParameterMomentState state
    )
    {
        return new OptimizerParameterMomentState(
            descriptor.Name,
            MuonStateStorage.CaptureMomentum(descriptor, state.FirstMoment)
        );
    }
}
