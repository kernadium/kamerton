using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Optimizer.State;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer.Muon;

/// <summary>Muon role policy and immutable storage admission; AdamW remainder uses its existing storage.</summary>
internal static class MuonStateStorage
{
    internal static OptimizerState CreateFresh(
        OptimizerConfiguration configuration,
        ParameterShapePlan plan,
        OptimizerParameterGenerationId generation
    )
    {
        OptimizerParameterMomentState[] entries = new OptimizerParameterMomentState[plan.Count];
        for (int index = 0; index < entries.Length; index++)
        {
            ParameterShapeDescriptor descriptor = plan[index];
            if (MuonBlockLayout.Owns(descriptor))
            {
                OptimizerMomentStorage momentum =
                    configuration.OptimizerVariant == OptimizerVariant.MuonHybrid32
                        ? MuonBinary32MomentumStorage.Fresh(descriptor)
                        : MuonMomentumStorage.Fresh(descriptor);
                entries[index] = new OptimizerParameterMomentState(descriptor.Name, momentum);
            }
            else
            {
                entries[index] = new OptimizerParameterMomentState(
                    descriptor.Name,
                    Binary32MomentStorage.CreateFresh(descriptor.Shape),
                    Binary32MomentStorage.CreateFresh(descriptor.Shape)
                );
            }
        }
        return OptimizerState.CreateAuthenticated(
            new OptimizerStatePayload(configuration.OptimizerVariant, plan, entries),
            UpdateCohortAgeState.CreateFresh(OptimizerCohortLayout.Create(plan).CohortCount),
            generation
        );
    }

    internal static void RequireEntry(
        OptimizerVariant variant,
        ParameterShapeDescriptor descriptor,
        OptimizerParameterMomentState entry
    )
    {
        bool muon = MuonBlockLayout.Owns(descriptor);
        if (!entry.HasSecondMoment != muon || !entry.FirstMoment.Shape.Equals(descriptor.Shape))
        {
            throw new OptimizerException("Muon role, momentum count or parameter shape differs.");
        }
        if (muon && variant == OptimizerVariant.MuonHybridBlockwise8Bit)
        {
            if (entry.FirstMoment is not MuonMomentumStorage stored)
            {
                throw new OptimizerException("Muon8 requires neuron-local linear code storage.");
            }
            stored.RequireDescriptor(descriptor);
            _ = MuonMomentumStorage.Create(descriptor, stored.Codes, stored.Scales);
        }
        else if (muon)
        {
            if (entry.FirstMoment is not MuonBinary32MomentumStorage binary)
            {
                throw new OptimizerException("Muon32 requires engine-owned binary32 momentum.");
            }
            _ = MuonBinary32MomentumStorage.Create(descriptor, binary.Values);
        }
        else
        {
            RequireBinary32(descriptor, entry.FirstMoment, OptimizerMomentKind.First);
            if (!muon)
            {
                RequireBinary32(descriptor, entry.SecondMoment, OptimizerMomentKind.Second);
            }
        }
    }

    internal static OptimizerStatePayload Capture(ParameterShapePlan plan, OptimizerState state)
    {
        OptimizerParameterMomentState[] entries = new OptimizerParameterMomentState[plan.Count];
        for (int index = 0; index < entries.Length; index++)
        {
            ParameterShapeDescriptor descriptor = plan[index];
            OptimizerParameterMomentState entry = state.Payload[index];
            RequireEntry(state.OptimizerVariant, descriptor, entry);
            entries[index] = !entry.HasSecondMoment
                ? new OptimizerParameterMomentState(descriptor.Name, CaptureMomentum(descriptor, entry.FirstMoment))
                : new OptimizerParameterMomentState(
                    descriptor.Name,
                    CaptureBinary32(descriptor, entry.FirstMoment, OptimizerMomentKind.First),
                    CaptureBinary32(descriptor, entry.SecondMoment, OptimizerMomentKind.Second)
                );
        }
        return new OptimizerStatePayload(state.OptimizerVariant, plan, entries);
    }

    internal static float[] Decode(ParameterShapeDescriptor descriptor, OptimizerMomentStorage storage) =>
        storage switch
        {
            MuonBinary32MomentumStorage binary => binary.Values.ToArray(),
            MuonMomentumStorage linear => linear.Decode(descriptor),
            _ => throw new OptimizerException("Muon momentum representation differs."),
        };

    internal static OptimizerMomentStorage CaptureMomentum(
        ParameterShapeDescriptor descriptor,
        OptimizerMomentStorage source
    ) =>
        source switch
        {
            MuonMomentumStorage linear => MuonMomentumStorage.Create(descriptor, linear.Codes, linear.Scales),
            MuonBinary32MomentumStorage binary => MuonBinary32MomentumStorage.Create(descriptor, binary.Values),
            _ => throw new OptimizerException("Muon momentum representation differs."),
        };

    private static Binary32MomentStorage CaptureBinary32(
        ParameterShapeDescriptor descriptor,
        OptimizerMomentStorage source,
        OptimizerMomentKind kind
    )
    {
        RequireBinary32(descriptor, source, kind);
        return Binary32MomentStorage.CreateAuthenticated(
            descriptor.Shape,
            kind,
            ((Binary32MomentStorage)source).Values
        );
    }

    private static void RequireBinary32(
        ParameterShapeDescriptor descriptor,
        OptimizerMomentStorage source,
        OptimizerMomentKind kind
    )
    {
        if (
            source is not Binary32MomentStorage binary
            || !source.Shape.Equals(descriptor.Shape)
            || (ulong)binary.Values.Length != descriptor.Shape.ElementCount
        )
        {
            throw new OptimizerException("Muon full-precision momentum or AdamW remainder representation differs.");
        }
        Binary32MomentStorage.RequireValues(kind, binary.Values);
    }
}
