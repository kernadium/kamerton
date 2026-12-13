using System;
using System.Collections.Generic;
using Kamerton.Contracts.Semantics;
using Kamerton.SnapshotArtifacts.EngineState;
using Kamerton.TensorPack;

namespace Kamerton.Optimized.Engine.Parameter;

/// <summary>Creates stable reopenable TensorPack records over an immutable primary registry.</summary>
internal static class ParameterRegistryRecordSources
{
    internal static IReadOnlyList<ITensorPackRecordSource> Create(OptimizedParameterRegistry parameters)
    {
        ArgumentNullException.ThrowIfNull(parameters);
        ITensorPackRecordSource[] records = new ITensorPackRecordSource[parameters.Count];
        for (int index = 0; index < records.Length; index++)
        {
            OptimizedParameterEntry entry = parameters[index];
            if (
                entry.Tensor.Descriptor.ElementDType != ElementDType.Binary32
                || entry.Tensor.Descriptor.ViewClass != TensorViewClass.ContiguousZeroOffsetRowMajor
            )
            {
                throw new EngineStateException("Engine checkpoints require fp32 master parameters.");
            }

            records[index] = new FloatingTensorRecordSource<float>(
                entry.Name.CanonicalName,
                entry.Tensor.BindDirectBinary32(entry.Name.CanonicalName)
            );
        }

        return records;
    }
}
