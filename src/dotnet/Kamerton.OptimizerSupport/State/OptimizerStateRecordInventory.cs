using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.TensorPack;

namespace Kamerton.OptimizerSupport.State;

/// <summary>
/// Optimizer-state record descriptors that need no engine rule: one parameter's moment records
/// for a given storage kind, the three age records and the physical name order.
/// </summary>
internal static class OptimizerStateRecordInventory
{
    internal static OptimizerStateRecordDescriptor[] CreateParameterEntries(
        IParameterShape descriptor,
        OptimizerMomentStorageKind storageKind,
        int parameterIndex
    )
    {
        string firstMomentName = descriptor.Name.CanonicalName + ".first_moment";
        string secondMomentName = descriptor.Name.CanonicalName + ".second_moment";
        if (storageKind == OptimizerMomentStorageKind.Binary32)
        {
            return
            [
                Entry(
                    firstMomentName,
                    ElementDType.Binary32,
                    descriptor.Shape,
                    OptimizerStateRecordRole.Binary32FirstMoment,
                    parameterIndex
                ),
                Entry(
                    secondMomentName,
                    ElementDType.Binary32,
                    descriptor.Shape,
                    OptimizerStateRecordRole.Binary32SecondMoment,
                    parameterIndex
                ),
            ];
        }

        if (storageKind != OptimizerMomentStorageKind.BlockwiseQ8)
        {
            throw new OptimizerException("Shared record layout cannot encode engine-owned storage.");
        }
        TensorShape scaleShape = new([OptimizerMomentShape.GetScaleCount(descriptor.Shape)]);
        return
        [
            Entry(
                firstMomentName + ".moment_code",
                ElementDType.Unsigned8,
                descriptor.Shape,
                OptimizerStateRecordRole.Q8FirstMomentCode,
                parameterIndex
            ),
            Entry(
                firstMomentName + ".moment_scale",
                ElementDType.Binary32,
                scaleShape,
                OptimizerStateRecordRole.Q8FirstMomentScale,
                parameterIndex
            ),
            Entry(
                secondMomentName + ".moment_code",
                ElementDType.Unsigned8,
                descriptor.Shape,
                OptimizerStateRecordRole.Q8SecondMomentCode,
                parameterIndex
            ),
            Entry(
                secondMomentName + ".moment_scale",
                ElementDType.Binary32,
                scaleShape,
                OptimizerStateRecordRole.Q8SecondMomentScale,
                parameterIndex
            ),
        ];
    }

    internal static OptimizerStateRecordDescriptor[] CreateAgeEntries(ulong cohortCount)
    {
        TensorShape productShape = new([cohortCount]);
        TensorShape scalarShape = new([]);
        return
        [
            Entry(
                "optimizer_state.first_beta_product",
                ElementDType.Binary32,
                productShape,
                OptimizerStateRecordRole.FirstBetaProduct,
                parameterIndex: -1
            ),
            Entry(
                "optimizer_state.second_beta_product",
                ElementDType.Binary32,
                productShape,
                OptimizerStateRecordRole.SecondBetaProduct,
                parameterIndex: -1
            ),
            Entry(
                "optimizer_state.update_count",
                ElementDType.Unsigned64,
                scalarShape,
                OptimizerStateRecordRole.UpdateCount,
                parameterIndex: -1
            ),
        ];
    }

    internal static int ComparePhysicalNames(
        OptimizerStateRecordDescriptor? left,
        OptimizerStateRecordDescriptor? right
    )
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);
        return TensorPackName.CompareUnsignedUtf8(TensorPackName.Encode(left.Name), TensorPackName.Encode(right.Name));
    }

    private static OptimizerStateRecordDescriptor Entry(
        string name,
        ElementDType dtype,
        TensorShape shape,
        OptimizerStateRecordRole role,
        int parameterIndex
    )
    {
        _ = TensorPackName.Encode(name);
        return new OptimizerStateRecordDescriptor(name, dtype, shape, role, parameterIndex);
    }
}
