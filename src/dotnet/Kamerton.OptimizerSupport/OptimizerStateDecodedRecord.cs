using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport;

/// <summary>One privately decoded optimizer record, never a retained serialized payload.</summary>
internal sealed class OptimizerStateDecodedRecord
{
    internal OptimizerStateDecodedRecord(OptimizerStateRecordDescriptor descriptor)
    {
        Descriptor = descriptor ?? throw new ArgumentNullException(nameof(descriptor));
        switch (descriptor.DType)
        {
            case ElementDType.Binary32:
                Binary32Values = OptimizerArrayAllocation.Allocate<float>(
                    descriptor.Shape.ElementCount,
                    "stream-decoded binary32 record"
                );
                break;
            case ElementDType.Unsigned8:
                Unsigned8Values = OptimizerArrayAllocation.Allocate<byte>(
                    descriptor.Shape.ElementCount,
                    "stream-decoded unsigned8 record"
                );
                break;
            case ElementDType.Unsigned64 when descriptor.Shape.Rank == 0:
                break;
            default:
                throw new OptimizerException("Optimizer-state record has an unsupported streamed dtype or shape.");
        }
    }

    internal float[]? Binary32Values { get; }

    internal OptimizerStateRecordDescriptor Descriptor { get; }

    internal bool IsComplete { get; set; }

    internal ulong Unsigned64Value { get; set; }

    internal byte[]? Unsigned8Values { get; }

    internal void Clear()
    {
        if (Binary32Values is not null)
        {
            Array.Clear(Binary32Values);
        }

        if (Unsigned8Values is not null)
        {
            Array.Clear(Unsigned8Values);
        }

        Unsigned64Value = 0;
    }
}
