using System;
using System.IO;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Runner.Training;
using Kamerton.TensorPack;

namespace Kamerton.Educational.Runner;

/// <summary>Whole-state request bound to the registered engine.load_state operation.</summary>
internal sealed record EducationalTrainingStateLoadRequest(
    EducationalTrainingState TrainingState,
    Stream ParameterSource,
    OptimizerStateArtifactSources OptimizerSources,
    EducationalTrainingStateArtifact Artifact
);

/// <summary>Whole-state dump request with private parameter and optimizer destinations.</summary>
internal sealed record EducationalTrainingStateDumpRequest(
    EducationalTrainingState TrainingState,
    ITensorPackStagedDestination ParameterDestination,
    IOptimizerArtifactStageSet OptimizerStageSet
);

/// <summary>Runner composition that keeps the engine decoder private to atomic state adoption.</summary>
internal static class RegisteredTrainingStateOperations
{
    internal static EducationalTrainingSnapshot LoadState(EducationalTrainingStateLoadRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(request.TrainingState);
        ArgumentNullException.ThrowIfNull(request.ParameterSource);
        ArgumentNullException.ThrowIfNull(request.OptimizerSources);
        ArgumentNullException.ThrowIfNull(request.Artifact);
        return request.TrainingState.LoadEngineState(
            request.ParameterSource,
            request.OptimizerSources,
            request.Artifact
        );
    }

    internal static EducationalTrainingStateDumpResult DumpState(EducationalTrainingStateDumpRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(request.TrainingState);
        ArgumentNullException.ThrowIfNull(request.ParameterDestination);
        ArgumentNullException.ThrowIfNull(request.OptimizerStageSet);
        return request.TrainingState.DumpEngineState(request.ParameterDestination, request.OptimizerStageSet);
    }
}
