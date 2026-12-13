using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport;

/// <summary>Consumer-owned write port for one privately buffered parameter generation.</summary>
internal interface IOptimizerParameterUpdateTransaction : IOptimizerParameterBlockWriter
{
    OptimizerParameterGenerationId SourceParameterGenerationId { get; }

    IOptimizerParameterSource Complete(OptimizerParameterGenerationId? resetGeneration = null);
}
