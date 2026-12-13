using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>Raw optimizer indices become a coordinate once, retaining the original first-refusal vocabulary.</summary>
internal static class NeuronCoordinateAdmission
{
    internal static NeuronCoordinate Read(int blockNumber, int intermediateIndex)
    {
        NeuronResetGenerationLedgerContract.RequireNonnegativeCoordinate(blockNumber, "block_number");
        NeuronResetGenerationLedgerContract.RequireNonnegativeCoordinate(intermediateIndex, "intermediate_index");
        return new NeuronCoordinate(blockNumber, intermediateIndex);
    }
}
