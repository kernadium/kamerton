using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.State;

/// <summary>Block count and intermediate width of the neuron grid a ledger may address.</summary>
/// <param name="BlockCount">Residual blocks; valid block numbers are 0 to BlockCount - 1.</param>
/// <param name="IntermediateWidth">
/// Neurons per block; valid intermediate indices are 0 to IntermediateWidth - 1.
/// </param>
internal readonly record struct NeuronBounds(int BlockCount, int IntermediateWidth);

/// <summary>
/// Engine-owned rules the shared neuron-reset-generation ledger and its codecs call: the neuron
/// bounds of the engine's admitted update-cohort layout and the engine's own advance algorithm.
/// </summary>
/// <typeparam name="TPlan">The engine's parameter-shape plan.</typeparam>
internal interface INeuronResetGenerationLedgerPolicy<TPlan>
    where TPlan : class
{
    /// <summary>Block count and intermediate width from the engine's admitted update-cohort layout.</summary>
    static abstract NeuronBounds DescribeNeuronBounds(TPlan parameterPlan);

    /// <summary>
    /// Sorted entries after one advance of the validated, sorted and distinct selected coordinates;
    /// refuses a coordinate already at the PRNG-001 maximum generation.
    /// </summary>
    static abstract NeuronResetGenerationEntry[] AdvanceEntries(
        IReadOnlyList<NeuronResetGenerationEntry> neuronResetGenerationEntries,
        ReadOnlySpan<NeuronCoordinate> coordinates
    );
}
