using System;
using System.Text;
using Kamerton.Contracts.Configuration;
using Kamerton.TensorPack;

namespace Kamerton.SnapshotArtifacts.EngineState;

/// <summary>Derives a finite read/write budget from the exact configuration-owned inventory.</summary>
internal static class EngineStateResourceBudget
{
    internal static TensorPackResourceBudget For(ParameterShapePlan parameterPlan)
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        try
        {
            ulong payloadByteCount = 0;
            ulong fileByteCount = TensorPackFormat.FileHeaderByteCount;
            for (int parameterIndex = 0; parameterIndex < parameterPlan.Count; parameterIndex++)
            {
                ParameterShapeDescriptor descriptor = parameterPlan[parameterIndex];
                ulong recordPayloadByteCount = checked(descriptor.Shape.ElementCount * sizeof(float));
                payloadByteCount = checked(payloadByteCount + recordPayloadByteCount);
                fileByteCount = checked(
                    fileByteCount
                    + TensorPackFormat.TensorRecordHeaderByteCount
                    + checked((ulong)descriptor.Shape.Rank * sizeof(ulong))
                    + checked((ulong)Encoding.UTF8.GetByteCount(descriptor.Name.CanonicalName))
                    + (TensorPackFormat.PayloadAlignmentByteCount - 1)
                    + recordPayloadByteCount
                );
            }

            return new TensorPackResourceBudget(fileByteCount, checked((uint)parameterPlan.Count), payloadByteCount);
        }
        catch (OverflowException error)
        {
            throw new EngineStateException(
                "Engine-state resource budget overflows its checked unsigned domain.",
                error
            );
        }
    }
}
