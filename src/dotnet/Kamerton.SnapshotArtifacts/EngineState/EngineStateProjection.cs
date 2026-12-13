using System;
using System.Collections.Generic;
using System.IO;
using Kamerton.Contracts.Configuration;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.TensorPack;
using Kamerton.TensorPack.Staging;

namespace Kamerton.SnapshotArtifacts.EngineState;

/// <summary>Projected name, shape, and element dtype for one engine parameter entry.</summary>
internal readonly record struct EngineStateEntryDescriptor(
    ParameterName Name,
    TensorShape Shape,
    ElementDType ElementDType
);

/// <summary>Shared mechanical projection and staged authentication for engine-owned parameter registries.</summary>
internal static class EngineStateProjection
{
    internal static void RequireInventory(
        ParameterShapePlan parameterPlan,
        int parameterCount,
        Func<int, EngineStateEntryDescriptor> getEntry
    )
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(getEntry);
        if (parameterCount != parameterPlan.Count)
        {
            throw new EngineStateException("Engine-state parameter count does not match the configuration-owned plan.");
        }

        for (int parameterIndex = 0; parameterIndex < parameterPlan.Count; parameterIndex++)
        {
            ParameterShapeDescriptor expected = parameterPlan[parameterIndex];
            EngineStateEntryDescriptor actual = getEntry(parameterIndex);
            if (
                !string.Equals(expected.Name.CanonicalName, actual.Name.CanonicalName, StringComparison.Ordinal)
                || !expected.Shape.Equals(actual.Shape)
                || actual.ElementDType != ElementDType.Binary32
            )
            {
                throw new EngineStateException(
                    "Engine-state parameter inventory disagrees with its configuration-owned plan."
                );
            }
        }
    }

    internal static EngineStateArtifact DumpState(
        ITensorPackStagedDestination destination,
        IReadOnlyList<ITensorPackRecordSource> recordSources,
        TensorPackResourceBudget budget,
        ParameterGenerationId parameterGenerationId
    )
    {
        ArgumentNullException.ThrowIfNull(destination);
        ArgumentNullException.ThrowIfNull(recordSources);
        ArgumentNullException.ThrowIfNull(budget);
        ArgumentNullException.ThrowIfNull(parameterGenerationId);
        TensorPackWriteResult write = TensorPackCodec.WriteTensorPack(destination, recordSources, budget);
        return new EngineStateArtifact(write.ByteCount, write.Sha256, parameterGenerationId);
    }

    internal static TCandidate LoadState<TSink, TCandidate>(
        Stream source,
        EngineStateArtifact artifact,
        TensorPackResourceBudget budget,
        TSink sink,
        Func<TSink, TCandidate> buildCandidate,
        Action<TSink> releaseCandidate
    )
        where TSink : Binary32ParameterRecordSink
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(artifact);
        ArgumentNullException.ThrowIfNull(budget);
        ArgumentNullException.ThrowIfNull(sink);
        ArgumentNullException.ThrowIfNull(buildCandidate);
        ArgumentNullException.ThrowIfNull(releaseCandidate);
        try
        {
            TensorPackCodec.ReadTensorPack(source, artifact.ByteCount, artifact.Sha256, budget, sink);
            TCandidate candidate = buildCandidate(sink);
            releaseCandidate(sink);
            return candidate;
        }
        catch
        {
            sink.Abort();
            throw;
        }
    }
}
