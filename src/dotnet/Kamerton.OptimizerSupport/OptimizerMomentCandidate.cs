using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport;

internal sealed partial class Binary32MomentStorage
{
    /// <summary>Validates and takes exclusive ownership of one private step-candidate buffer.</summary>
    internal static Binary32MomentStorage CreateOwnedCandidate(
        TensorShape shape,
        OptimizerMomentKind momentKind,
        float[] ownedValues
    )
    {
        ArgumentNullException.ThrowIfNull(shape);
        ArgumentNullException.ThrowIfNull(ownedValues);
        RequireMomentKind(momentKind);
        int expectedLength = OptimizerArrayAllocation.RequireLength(shape.ElementCount, "moment tensor");
        if (ownedValues.Length != expectedLength)
        {
            throw new OptimizerException("Binary32 moment length does not match its logical shape.");
        }

        RequireValues(momentKind, ownedValues);
        return new Binary32MomentStorage(shape, ownedValues);
    }
}

internal sealed partial class BlockwiseQ8MomentStorage
{
    /// <summary>Validates and takes exclusive ownership of private step-candidate buffers.</summary>
    internal static BlockwiseQ8MomentStorage CreateOwnedCandidate(
        IParameterShape descriptor,
        OptimizerMomentKind momentKind,
        byte[] ownedCodes,
        float[] ownedScales
    )
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        ArgumentNullException.ThrowIfNull(ownedCodes);
        ArgumentNullException.ThrowIfNull(ownedScales);
        if (momentKind is not OptimizerMomentKind.First and not OptimizerMomentKind.Second)
        {
            throw new OptimizerException("Moment kind is outside the closed Adam registry.");
        }

        int expectedCodeCount = OptimizerArrayAllocation.RequireLength(descriptor.Shape.ElementCount, "moment code");
        int expectedScaleCount = OptimizerArrayAllocation.RequireLength(
            OptimizerMomentShape.GetScaleCount(descriptor.Shape),
            "moment scale"
        );
        if (ownedCodes.Length != expectedCodeCount || ownedScales.Length != expectedScaleCount)
        {
            throw new OptimizerException("Q8 moment code or scale length does not match its logical shape.");
        }

        OptimizerQ8Codebooks.EnsureAuthenticated();
        RequireBlocks(momentKind, ownedCodes, ownedScales);
        return new BlockwiseQ8MomentStorage(descriptor.Shape, momentKind, ownedCodes, ownedScales);
    }
}
