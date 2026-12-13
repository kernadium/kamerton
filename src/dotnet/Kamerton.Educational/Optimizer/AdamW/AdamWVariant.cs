using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.State;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer.AdamW;

/// <summary>Today's closed AdamW family: one update law, with two between-step moment representations.</summary>
/// <remarks>This is not a claim that future optimizer algorithms share AdamW's law.</remarks>
internal closed class AdamWVariant
{
    private AdamWVariant() { }

    internal static AdamWVariant From(OptimizerVariant variant)
    {
        return variant switch
        {
            OptimizerVariant.AdamW32 => Binary32.Instance,
            OptimizerVariant.HybridBlockwiseAdamW8Bit => HybridBlockwise.Instance,
            _ => throw new OptimizerException("Optimizer variant is outside the closed OPT-STATE-001 registry."),
        };
    }

    internal abstract OptimizerMomentStorageKind MomentStorageFor(ParameterShapeDescriptor descriptor);

    internal abstract OptimizerVariant Identity { get; }

    internal abstract void RequireStorage(ParameterShapeDescriptor descriptor, OptimizerParameterMomentState entry);

    internal OptimizerStatePayload CreatePayload(
        ParameterShapePlan parameterPlan,
        OptimizerParameterMomentState[] entries
    )
    {
        return new OptimizerStatePayload(this, parameterPlan, entries);
    }

    private sealed class Binary32 : AdamWVariant
    {
        internal static Binary32 Instance { get; } = new();

        internal override OptimizerMomentStorageKind MomentStorageFor(ParameterShapeDescriptor descriptor)
        {
            return OptimizerMomentStorageKind.Binary32;
        }

        internal override OptimizerVariant Identity => OptimizerVariant.AdamW32;

        internal override void RequireStorage(ParameterShapeDescriptor descriptor, OptimizerParameterMomentState entry)
        {
            if (entry.FirstMoment is not Binary32MomentStorage || entry.SecondMoment is not Binary32MomentStorage)
            {
                throw new OptimizerException("AdamW32 payload moments must all use fp32 storage.");
            }
        }
    }

    private sealed class HybridBlockwise : AdamWVariant
    {
        internal static HybridBlockwise Instance { get; } = new();

        internal override OptimizerMomentStorageKind MomentStorageFor(ParameterShapeDescriptor descriptor)
        {
            // OPT-STATE-001: only matrices with at least 4096 elements use tensor-local q8 blocks of 256.
            bool eligible =
                descriptor.Kind == ParameterKind.MatrixWeight
                && descriptor.Shape.ElementCount >= OptimizerParameterSemantics.BlockwiseQ8ElementThreshold;
            return eligible ? OptimizerMomentStorageKind.BlockwiseQ8 : OptimizerMomentStorageKind.Binary32;
        }

        internal override OptimizerVariant Identity => OptimizerVariant.HybridBlockwiseAdamW8Bit;

        internal override void RequireStorage(ParameterShapeDescriptor descriptor, OptimizerParameterMomentState entry)
        {
            OptimizerMomentStorageKind expected = MomentStorageFor(descriptor);
            if (
                entry.FirstMoment.StorageKind != expected
                || entry.SecondMoment.StorageKind != expected
                || (
                    entry.FirstMoment is BlockwiseQ8MomentStorage first && first.MomentKind != OptimizerMomentKind.First
                )
                || (
                    entry.SecondMoment is BlockwiseQ8MomentStorage second
                    && second.MomentKind != OptimizerMomentKind.Second
                )
            )
            {
                throw new OptimizerException("Hybrid payload representation does not match parameter eligibility.");
            }
        }
    }
}
