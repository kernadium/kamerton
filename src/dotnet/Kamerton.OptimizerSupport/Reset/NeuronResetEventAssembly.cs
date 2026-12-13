using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.Reset;

/// <summary>
/// Builds the reset event from the authenticated slices: it names the three projections of each block
/// from the plan's GRAPH-001 order and binds each slice to the digests of its up-projection row,
/// gate-projection row and down-projection column.
/// </summary>
internal static class NeuronResetEventAssembly
{
    /// <summary>The names of one block's up, gate and down projection weights.</summary>
    internal static (
        ParameterName UpProjection,
        ParameterName GateProjection,
        ParameterName DownProjection
    ) ProjectionNames(IReadOnlyList<IParameterShape> plan, int blockNumber)
    {
        // GRAPH-001 plan order: the input projection, then per block the normalization scale and the up, gate and
        // down projection weights. A block starts after the input projection and the blocks before it.
        int blockStart = checked(1 + (GraphParameterRegions.DescriptorsPerBlock * blockNumber));
        return (plan[blockStart + 1].Name, plan[blockStart + 2].Name, plan[blockStart + 3].Name);
    }

    /// <summary>
    /// The event for the slices. Its post-parameter generation is a stand-in, the current one: the engine's binding
    /// hashes the event with that field removed and then sets the real post generation.
    /// </summary>
    internal static NeuronResetEvent Create(
        IReadOnlyList<IParameterShape> parameterPlan,
        NeuronResetRequestAuthority authority,
        IOptimizerStateAuthority currentState,
        IReadOnlyList<AuthenticatedNeuronResetSlice> slices,
        string nextLedgerSha256
    )
    {
        NeuronResetEventSlice[] eventSlices = new NeuronResetEventSlice[slices.Count];
        for (int index = 0; index < eventSlices.Length; index++)
        {
            AuthenticatedNeuronResetSlice slice = slices[index];
            (ParameterName upProjection, ParameterName gateProjection, ParameterName downProjection) = ProjectionNames(
                parameterPlan,
                slice.Selection.BlockNumber
            );
            eventSlices[index] = new NeuronResetEventSlice(
                slice.Selection.BlockNumber,
                slice.Selection.IntermediateIndex,
                slice.Selection.UpdateCohortOrdinal,
                slice.Selection.ResetGeneration,
                NeuronResetSliceDigest.Hash(upProjection, slice.UpProjectionRow),
                NeuronResetSliceDigest.Hash(gateProjection, slice.GateProjectionRow),
                NeuronResetSliceDigest.Hash(downProjection, slice.DownProjectionColumn)
            );
        }

        return new NeuronResetEvent(
            authority.ActionIdentitySha256,
            authority.InitializationEventIdentitySha256,
            authority.PolicyIdentitySha256,
            authority.ParameterSeedIdentity,
            currentState.OptimizerVariant,
            eventSlices,
            currentState.ParameterGenerationId.Value,
            currentState.ParameterGenerationId.Value,
            authority.GenerationLedgerSha256,
            nextLedgerSha256
        );
    }
}
