using System;
using System.IO;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.SnapshotArtifacts.EngineState;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Engine.State;

/// <summary>Typed input for the inverse authenticated engine-state projection.</summary>
internal sealed record EngineStateLoadRequest(
    ParameterShapePlan ParameterPlan,
    Stream Source,
    EngineStateArtifact Artifact
);

/// <summary>Typed input for one privately staged engine-state projection.</summary>
internal sealed record EngineStateDumpRequest(
    ParameterShapePlan ParameterPlan,
    ParameterRegistry Parameters,
    ITensorPackStagedDestination Destination
);

/// <summary>Complete private engine candidate and its independently authenticated artifact.</summary>
internal sealed record EngineStateLoadResult(ParameterRegistry Parameters, EngineStateArtifact Artifact);

/// <summary>
/// Projects only the engine-owned ParameterRegistry. Runner code coordinates this candidate with
/// separately staged optimizer and ledger state before adopting one complete training snapshot.
/// </summary>
internal static class EngineStateOperations
{
    internal static EngineStateArtifact DumpState(EngineStateDumpRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(request.ParameterPlan);
        ArgumentNullException.ThrowIfNull(request.Parameters);
        ArgumentNullException.ThrowIfNull(request.Destination);
        EngineStateProjection.RequireInventory(request.ParameterPlan, request.Parameters.Count, parameterIndex =>
        {
            ParameterRegistryEntry actual = request.Parameters[parameterIndex];
            return new EngineStateEntryDescriptor(actual.Name, actual.Tensor.Shape, actual.Tensor.ElementDType);
        });
        return EngineStateProjection.DumpState(
            request.Destination,
            ParameterRegistryRecordSources.Create(request.Parameters),
            EngineStateResourceBudget.For(request.ParameterPlan),
            request.Parameters.ParameterGenerationId
        );
    }

    internal static EngineStateLoadResult LoadState(EngineStateLoadRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(request.ParameterPlan);
        ArgumentNullException.ThrowIfNull(request.Source);
        ArgumentNullException.ThrowIfNull(request.Artifact);
        ParameterRegistry candidate = EngineStateProjection.LoadState(
            request.Source,
            request.Artifact,
            EngineStateResourceBudget.For(request.ParameterPlan),
            new EngineStateStagedRecordSink(request.ParameterPlan),
            sink => sink.CreateCandidate().RestoreGeneration(request.Artifact.ParameterGenerationId),
            static sink => sink.ReleaseCandidate()
        );
        return new EngineStateLoadResult(candidate, request.Artifact);
    }
}
